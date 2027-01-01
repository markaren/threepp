// CPU cloth: threepp::Cloth and threepp::ClothMesh from extras/cloth, and
// threepp::Garment and threepp::GarmentSkin for what characters wear, exposed to
// Python.
//
// Cloth is the XPBD solver (particles, triangles, pins, colliders, wind);
// ClothMesh welds a BufferGeometry's vertices into a Cloth and writes positions
// and normals back after each step, so to both renderers the geometry is a
// plain animated mesh. From Python it is the C++ usage line for line:
//
//     geo = tp.PlaneGeometry(1.1, 0.8, 22, 16)
//     flag = tp.ClothMesh(geo)
//     flag.cloth.pin_many(flag.particles_where(x_max=-0.549))
//     flag.cloth.set_wind(tp.Vector3(6, 0, 0))
//     ...each frame: flag.update(dt)
//
// Everything per particle crosses the boundary as a numpy array in one call,
// so a host never loops over particles in Python: positions and normals come
// out as (N, 3) float32 copies, and a moving hoist is re-pinned with one
// pin_many(indices, targets) per frame. The wind field callback is the one
// exception, and it is opt-in: it is called once per particle per step, which
// is fine for a few hundred particles and a reason to prefer set_wind (a
// uniform wind with the solver's own gusts) for anything per-frame.
//
// Garment is the C++ usage line for line too:
//
//     jacket = tp.Garment(points, triangles)          # as they lie in the bind pose
//     jacket.set_skin(bones, weights)                 # (N, 4) each
//     jacket.set_body(body_points, body_triangles, body_bones, body_weights)
//     jacket.set_reach(reach)
//     skin = tp.GarmentSkin(jacket, positions, normals)
//     ...each frame, after scene.update_matrix_world():
//     jacket.step(dt, skeleton); skin.write(jacket, mesh.geometry)
#include "bindings.hpp"

#include "threepp/extras/cloth/Cloth.hpp"
#include "threepp/extras/cloth/Garment.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace threepp_py {

    namespace {

        using namespace threepp;

        using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
        using IndexArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

        // (N, 3) float32 copy of a vector of Vector3. A copy, not a view: the
        // solver owns the storage and a view would outlive nothing it can see.
        py::array_t<float> toArray(const std::vector<Vector3>& v) {
            py::array_t<float> out({static_cast<py::ssize_t>(v.size()), py::ssize_t{3}});
            float* o = out.mutable_data();
            for (size_t i = 0; i < v.size(); ++i) {
                o[i * 3] = v[i].x;
                o[i * 3 + 1] = v[i].y;
                o[i * 3 + 2] = v[i].z;
            }
            return out;
        }

        // Any (N, 3) float array, or a flat array of 3N, as Vector3s.
        std::vector<Vector3> toVectors(const FloatArray& a, const char* what) {
            if (a.size() % 3 != 0 || (a.ndim() == 2 && a.shape(1) != 3) || a.ndim() > 2) {
                throw std::invalid_argument(std::string(what) + ": expected an (N, 3) array");
            }
            const float* p = a.data();
            std::vector<Vector3> out(static_cast<size_t>(a.size() / 3));
            for (size_t i = 0; i < out.size(); ++i) out[i].set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
            return out;
        }

        // A flat (or (M, 3)) integer array as particle indices, checked
        // against the particle count so a bad index raises instead of
        // writing out of bounds.
        std::vector<size_t> toIndices(const IndexArray& a, size_t count, const char* what) {
            const std::int64_t* p = a.data();
            std::vector<size_t> out(static_cast<size_t>(a.size()));
            for (size_t i = 0; i < out.size(); ++i) {
                if (p[i] < 0 || static_cast<size_t>(p[i]) >= count) {
                    throw std::out_of_range(std::string(what) + ": particle index " + std::to_string(p[i]) + " out of range");
                }
                out[i] = static_cast<size_t>(p[i]);
            }
            return out;
        }

        // A ClothMesh writes into the position and normal attributes the geometry had when it
        // was made. Writing after one was replaced would go to memory that is gone.
        class GuardedClothMesh: public ClothMesh {

        public:
            GuardedClothMesh(std::shared_ptr<BufferGeometry> geometry, const Cloth::Params& params, float weld)
                : ClothMesh(*geometry, params, weld), geometry_(std::move(geometry)),
                  position_(attributeId("position")), normal_(attributeId("normal")) {}

            void update(float dt) {
                requireAttributes();
                ClothMesh::update(dt);
            }

            void write() {
                requireAttributes();
                ClothMesh::write();
            }

        private:
            std::shared_ptr<BufferGeometry> geometry_;
            std::uint64_t position_;
            std::uint64_t normal_;

            [[nodiscard]] std::uint64_t attributeId(const std::string& name) const {
                const auto* attribute = geometry_->getAttribute<float>(name);
                return attribute ? attribute->id : 0;
            }

            void requireAttributes() const {
                if (attributeId("position") != position_ || attributeId("normal") != normal_) {
                    throw std::runtime_error("ClothMesh: the geometry's position or normal attribute was replaced; "
                                             "write into it with update_attribute, or make a new ClothMesh");
                }
            }
        };

        // Three indices per triangle, flat or (M, 3). The solvers check them
        // against their particles; here only that they fit.
        std::vector<unsigned int> toTriangles(const IndexArray& a, const char* what) {
            std::vector<unsigned int> out(static_cast<size_t>(a.size()));
            const std::int64_t* p = a.data();
            for (size_t i = 0; i < out.size(); ++i) {
                if (p[i] < 0 || p[i] > std::numeric_limits<unsigned int>::max()) {
                    throw std::invalid_argument(std::string(what) + ": negative or oversized index");
                }
                out[i] = static_cast<unsigned int>(p[i]);
            }
            return out;
        }

        // (N, 4), or flat. The solver checks N.
        void requireFours(const py::array& a, const char* what) {
            if (a.ndim() > 2 || (a.ndim() == 2 && a.shape(1) != 4)) throw std::invalid_argument(std::string(what) + ": expected (N, 4) bones and weights");
        }

        std::vector<int> toBones(const IndexArray& a, const char* what) {
            requireFours(a, what);
            std::vector<int> out(static_cast<size_t>(a.size()));
            const std::int64_t* p = a.data();
            for (size_t i = 0; i < out.size(); ++i) {
                if (p[i] < 0 || p[i] > std::numeric_limits<int>::max()) throw std::invalid_argument(std::string(what) + ": negative or oversized bone");
                out[i] = static_cast<int>(p[i]);
            }
            return out;
        }

        std::vector<std::uint32_t> toMasks(const IndexArray& a, const char* what) {
            std::vector<std::uint32_t> out(static_cast<size_t>(a.size()));
            const std::int64_t* p = a.data();
            for (size_t i = 0; i < out.size(); ++i) {
                if (p[i] < 0 || p[i] > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument(std::string(what) + ": a mask is 32 bits, 0 to 0xFFFFFFFF");
                out[i] = static_cast<std::uint32_t>(p[i]);
            }
            return out;
        }

        std::vector<float> toFloats(const FloatArray& a) { return {a.data(), a.data() + a.size()}; }

        std::vector<float> toWeights(const FloatArray& a, const char* what) {
            requireFours(a, what);
            return toFloats(a);
        }

        // (B, 4, 4), the translation in the last column, as Matrix4.to_numpy() has it.
        std::vector<Matrix4> toMatrices(const FloatArray& a) {
            if (a.ndim() != 3 || a.shape(1) != 4 || a.shape(2) != 4) throw std::invalid_argument("Garment.step: expected (B, 4, 4) bone matrices");
            std::vector<Matrix4> out(static_cast<size_t>(a.shape(0)));
            const float* p = a.data();
            for (size_t b = 0; b < out.size(); ++b) {
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) out[b].elements[static_cast<size_t>(4 * c + r)] = p[16 * b + 4 * r + c];
                }
            }
            return out;
        }

        py::array_t<std::int64_t> indexArray(const std::vector<size_t>& v) {
            py::array_t<std::int64_t> out(static_cast<py::ssize_t>(v.size()));
            std::int64_t* o = out.mutable_data();
            for (size_t i = 0; i < v.size(); ++i) o[i] = static_cast<std::int64_t>(v[i]);
            return out;
        }

    }// namespace

    void init_cloth(py::module_& m) {

        auto cloth = py::class_<Cloth>(m, "Cloth",
                                       "XPBD cloth on the CPU: particles, triangles, pins, sphere/capsule/plane "
                                       "colliders and wind as pressure on each triangle. Works in whatever space "
                                       "its positions are in: gravity, wind, pins and colliders are in that space. "
                                       "Single-threaded and order-fixed, so the same inputs and dt sequence give "
                                       "bit-identical positions. Usually reached through ClothMesh.cloth.");

        py::class_<Cloth::Params>(cloth, "Params")
                .def(py::init<>())
                .def_readwrite("gravity", &Cloth::Params::gravity, "m/s2, in the solver's space")
                .def_readwrite("substeps", &Cloth::Params::substeps,
                               "Substeps per step(); each runs one pass over the constraints.")
                .def_readwrite("max_step", &Cloth::Params::maxStep,
                               "A step() longer than this (s) is clamped, so a hitch does not launch the cloth.")
                .def_readwrite("areal_density", &Cloth::Params::arealDensity,
                               "Mass per area, kg/m2; flag polyester is about 0.1-0.15. Read at construction.")
                .def_readwrite("stretch_compliance", &Cloth::Params::stretchCompliance,
                               "m/N; 0 = inextensible as far as the substeps allow.")
                .def_readwrite("bend_compliance", &Cloth::Params::bendCompliance, "m/N; larger bends more easily.")
                .def_readwrite("damping", &Cloth::Params::damping, "Fraction of velocity lost per second.")
                .def_readwrite("air_density", &Cloth::Params::airDensity, "kg/m3")
                .def_readwrite("normal_drag", &Cloth::Params::normalDrag, "Pressure coefficient across the sheet.")
                .def_readwrite("tangent_drag", &Cloth::Params::tangentDrag, "Friction coefficient along the sheet.")
                .def_readwrite("flapping", &Cloth::Params::flapping,
                               "Amplitude of the flapping pressure wave, as a fraction of the dynamic pressure "
                               "of the flow along the sheet.")
                .def_readwrite("gustiness", &Cloth::Params::gustiness,
                               "0 = steady wind; 1 = speed +-50 % and direction +-25 degrees, in waves that "
                               "travel downwind. Applies to set_wind, not to a wind field.")
                .def_readwrite("collider_slip", &Cloth::Params::colliderSlip,
                               "Tangential velocity kept on contact (1 = no friction).")
                .def_readwrite("thickness", &Cloth::Params::thickness, "m of padding on every collider.");

        cloth.def(py::init([](const FloatArray& positions, const IndexArray& indices, const Cloth::Params& params) {
                      return std::make_unique<Cloth>(toVectors(positions, "Cloth"), toTriangles(indices, "Cloth"), params);
                  }),
                  py::arg("positions"), py::arg("indices"), py::arg("params") = Cloth::Params{},
                  "positions: (N, 3) float; indices: three per triangle, flat or (M, 3).")
                .def_readwrite("params", &Cloth::params,
                               "Live parameters; areal_density only matters at construction.")
                .def("particle_count", &Cloth::particleCount)
                .def("triangle_count", &Cloth::triangleCount)
                .def("stretch_constraint_count", &Cloth::stretchConstraintCount)
                .def("bend_constraint_count", &Cloth::bendConstraintCount)
                .def_property_readonly("positions", [](const Cloth& c) { return toArray(c.positions()); },
                                       "(N, 3) float32 copy of the particle positions.")
                .def_property_readonly("velocities", [](const Cloth& c) { return toArray(c.velocities()); },
                                       "(N, 3) float32 copy of the particle velocities, m/s.")
                .def_property_readonly("normals", [](const Cloth& c) { return toArray(c.normals()); },
                                       "(N, 3) float32 copy of the area-weighted vertex normals, refreshed by step().")
                .def_property_readonly("indices", [](const Cloth& c) {
                    const auto& t = c.indices();
                    py::array_t<std::uint32_t> out({static_cast<py::ssize_t>(t.size() / 3), py::ssize_t{3}});
                    std::copy(t.begin(), t.end(), out.mutable_data());
                    return out; }, "(M, 3) uint32 copy of the triangles' particle indices.")
                .def_property_readonly("pinned", [](const Cloth& c) {
                    py::array_t<bool> out(static_cast<py::ssize_t>(c.particleCount()));
                    bool* o = out.mutable_data();
                    for (size_t i = 0; i < c.particleCount(); ++i) o[i] = c.isPinned(i);
                    return out; }, "(N,) bool: which particles are pinned.")
                // ── Pins ──────────────────────────────────────────────────
                .def("pin", py::overload_cast<size_t>(&Cloth::pin), py::arg("i"),
                     "Hold particle i where it is now.")
                .def("pin", py::overload_cast<size_t, const Vector3&>(&Cloth::pin), py::arg("i"), py::arg("target"),
                     "Hold particle i at target; called each frame with a moving target, the particle is "
                     "carried there over the next step's substeps.")
                .def("unpin", &Cloth::unpin, py::arg("i"))
                .def("is_pinned", &Cloth::isPinned, py::arg("i"))
                .def("pin_many", [](Cloth& c, const IndexArray& indices, std::optional<FloatArray> targets) {
                         const auto idx = toIndices(indices, c.particleCount(), "pin_many");
                         if (!targets) {
                             for (const size_t i : idx) c.pin(i);
                             return;
                         }
                         const auto t = toVectors(*targets, "pin_many");
                         if (t.size() != idx.size()) throw std::invalid_argument("pin_many: one target per index");
                         for (size_t k = 0; k < idx.size(); ++k) c.pin(idx[k], t[k]);
                     },
                     py::arg("indices"), py::arg("targets") = py::none(),
                     "pin(i) or pin(i, target) for many particles in one call: indices a flat integer array, "
                     "targets None (hold where they are) or an (N, 3) array, one per index. Call it each frame "
                     "with the targets of a moving hoist.")
                .def("unpin_many", [](Cloth& c, const IndexArray& indices) {
                         for (const size_t i : toIndices(indices, c.particleCount(), "unpin_many")) c.unpin(i);
                     },
                     py::arg("indices"))
                // ── Wind ──────────────────────────────────────────────────
                .def("set_wind", &Cloth::setWind, py::arg("wind"),
                     "Air velocity, m/s, in the solver's space. The air each triangle feels is this (with "
                     "params.gustiness) minus the triangle's own velocity.")
                .def("wind", &Cloth::wind)
                .def("set_wind_field", &Cloth::setWindField, py::arg("field"),
                     "Replace set_wind (and its gusts) by field(position: Vector3, time: float) -> Vector3, "
                     "called once per particle per step(), from Python: fine for a few hundred particles, "
                     "costly beyond. None goes back to set_wind.")
                // ── Colliders ─────────────────────────────────────────────
                .def("add_sphere", &Cloth::addSphere, py::arg("center"), py::arg("radius"),
                     "Returns a handle for set_sphere.")
                .def("add_capsule", &Cloth::addCapsule, py::arg("a"), py::arg("b"), py::arg("radius"),
                     "Returns a handle for set_capsule (spheres and capsules share one list).")
                .def("set_sphere", &Cloth::setSphere, py::arg("handle"), py::arg("center"), py::arg("radius"))
                .def("set_capsule", &Cloth::setCapsule, py::arg("handle"), py::arg("a"), py::arg("b"), py::arg("radius"))
                .def("add_plane", &Cloth::addPlane, py::arg("point"), py::arg("normal"),
                     "The cloth stays on the side normal points to. Returns a handle for set_plane.")
                .def("set_plane", &Cloth::setPlane, py::arg("handle"), py::arg("point"), py::arg("normal"))
                .def("clear_colliders", &Cloth::clearColliders)
                // ── Stepping ──────────────────────────────────────────────
                .def_property_readonly("time", &Cloth::time, "Simulated seconds so far.")
                // No call_guard release here: a wind field calls back into
                // Python on this thread, and the step is a fraction of a
                // millisecond for a flag, shorter than a release is worth.
                .def("step", &Cloth::step, py::arg("dt"), "Advance by dt seconds (clamped to params.max_step).");

        py::class_<GuardedClothMesh>(m, "ClothMesh",
                                     "A Cloth bound to a BufferGeometry: vertices that share a position become one "
                                     "particle, and update(dt) steps the cloth and writes positions and normals back. "
                                     "The cloth works in the geometry's own space, so keep the mesh unrotated and "
                                     "unscaled (or give gravity, wind, pins and colliders in its frame).")
                .def(py::init([](std::shared_ptr<BufferGeometry> geometry, const Cloth::Params& params, float weld) {
                         if (!geometry) throw std::invalid_argument("ClothMesh: geometry is None");
                         return std::make_unique<GuardedClothMesh>(std::move(geometry), params, weld);
                     }),
                     py::arg("geometry"), py::arg("params") = Cloth::Params{}, py::arg("weld_distance") = 1e-5f)
                .def_property_readonly("cloth", py::overload_cast<>(&ClothMesh::cloth),
                                       py::return_value_policy::reference_internal)
                .def("particle_of", &ClothMesh::particleOf, py::arg("vertex"),
                     "The particle a geometry vertex was welded into.")
                .def("particles_where", [](const GuardedClothMesh& c, const std::function<bool(const Vector3&)>& predicate) {
                         return indexArray(c.particlesWhere(predicate));
                     },
                     py::arg("predicate"),
                     "Indices (int64 array) of the particles whose present position satisfies "
                     "predicate(Vector3) -> bool; called once per particle, so a set-up call, not a per-frame one.")
                .def("particles_where", [](const GuardedClothMesh& c, float xMin, float xMax, float yMin, float yMax, float zMin, float zMax) {
                         return indexArray(c.particlesWhere([&](const Vector3& p) {
                             return p.x >= xMin && p.x <= xMax && p.y >= yMin && p.y <= yMax && p.z >= zMin && p.z <= zMax;
                         }));
                     },
                     py::arg("x_min") = -std::numeric_limits<float>::infinity(),
                     py::arg("x_max") = std::numeric_limits<float>::infinity(),
                     py::arg("y_min") = -std::numeric_limits<float>::infinity(),
                     py::arg("y_max") = std::numeric_limits<float>::infinity(),
                     py::arg("z_min") = -std::numeric_limits<float>::infinity(),
                     py::arg("z_max") = std::numeric_limits<float>::infinity(),
                     "Indices (int64 array) of the particles inside a box, bounds inclusive; for pinning an "
                     "edge or a corner without knowing the vertex layout. For any other predicate, test "
                     "cloth.positions with numpy.")
                .def("update", &GuardedClothMesh::update, py::arg("dt"), "Step the cloth by dt and write the geometry.")
                .def("write", &GuardedClothMesh::write,
                     "Write the cloth's positions and normals into the geometry without stepping.");

        auto garment = py::class_<Garment>(m, "Garment",
                                           "A garment worn by a skinned character (a jacket, a coat, a skirt), simulated live on the "
                                           "CPU against the moving body inside it and against itself. Each particle has the place "
                                           "skinning would give it and a reach, the farthest it may be from there. XPBD with small "
                                           "steps on several threads; the same inputs on the same machine give bit-identical "
                                           "positions. Metres, in the bones' world. The sheet needs one particle for each place: "
                                           "weld a mesh that is split along its texture's seams first. The body may be split.");

        py::class_<Garment::Params>(garment, "Params")
                .def(py::init<>())
                .def_readwrite("gravity", &Garment::Params::gravity, "m/s2")
                .def_readwrite("substeps", &Garment::Params::substeps,
                               "In a sixtieth of a second; a shorter step takes fewer, so the cloth is the same at "
                               "any frame rate.")
                .def_readwrite("max_step", &Garment::Params::maxStep, "A step() longer than this (s) is clamped.")
                .def_readwrite("density", &Garment::Params::density,
                               "Mass per area, kg/m2; a lined leather jacket is about 0.9. Read at construction and "
                               "by set_reach.")
                .def_readwrite("stretch_compliance", &Garment::Params::stretchCompliance,
                               "m/N; 0 = as stiff as the substeps allow.")
                .def_readwrite("bend_stiffness", &Garment::Params::bendStiffness,
                               "The sheet's, in N m, whatever the mesh's fineness: about 1e-5 for shirt cotton, 1e-3 "
                               "to 1e-2 for jacket leather.")
                .def_readwrite("bend_damping", &Garment::Params::bendDamping, "How fast a fold's movement dies, s.")
                .def_readwrite("rest_bend", &Garment::Params::restBend,
                               "The share of the rest shape's curvature the sheet springs back to.")
                .def_readwrite("thickness", &Garment::Params::thickness, "m the sheet's middle keeps from the body.")
                .def_readwrite("layer", &Garment::Params::layer,
                               "m the sheet keeps from other parts of itself; 0 = no self-contact.")
                .def_readwrite("friction", &Garment::Params::friction, "Coulomb friction against the body and itself.")
                .def_readwrite("damping", &Garment::Params::damping, "Velocity against the skinned pose lost per second.")
                .def_readwrite("drag", &Garment::Params::drag, "Air drag across the sheet: 0.5 * air density * coefficient.");

        garment.def(py::init([](const FloatArray& positions, const IndexArray& indices, const Garment::Params& params) {
                        return std::make_unique<Garment>(toVectors(positions, "Garment"), toTriangles(indices, "Garment"), params);
                    }),
                    py::arg("positions"), py::arg("indices"), py::arg("params") = Garment::Params{},
                    "positions: (N, 3) float, as the garment lies in the bind pose; indices: three per triangle, flat "
                    "or (M, 3).")
                .def_readwrite("params", &Garment::params, "Live parameters, but for density.")
                .def("particle_count", &Garment::particleCount)
                .def("stretch_constraint_count", &Garment::stretchCount)
                .def("bend_constraint_count", &Garment::bendCount)
                .def("contact_count", &Garment::touchCount, "Pairs of particles that could touch in the last step.")
                .def_property_readonly("positions", [](const Garment& g) {
                    py::array_t<float> out({static_cast<py::ssize_t>(g.particleCount()), py::ssize_t{3}});
                    float* o = out.mutable_data();
                    for (size_t i = 0; i < g.particleCount(); ++i) {
                        const Vector3 p = g.position(i);
                        o[3 * i] = p.x;
                        o[3 * i + 1] = p.y;
                        o[3 * i + 2] = p.z;
                    }
                    return out; }, "(N, 3) float32 copy of the particle positions in the world.")
                .def_property_readonly("normals", [](const Garment& g) {
                    py::array_t<float> out({static_cast<py::ssize_t>(g.particleCount()), py::ssize_t{3}});
                    float* o = out.mutable_data();
                    for (const auto& n : g.normals()) {
                        *o++ = n.x;
                        *o++ = n.y;
                        *o++ = n.z;
                    }
                    return out; }, "(N, 3) float32 copy of the area-weighted vertex normals, refreshed by step().")
                .def_property_readonly("indices", [](const Garment& g) {
                    const auto& t = g.indices();
                    py::array_t<std::uint32_t> out({static_cast<py::ssize_t>(t.size() / 3), py::ssize_t{3}});
                    std::copy(t.begin(), t.end(), out.mutable_data());
                    return out; }, "(M, 3) uint32 copy of the triangles' particle indices.")
                // ── What it is worn on ────────────────────────────────────
                .def("set_skin", [](Garment& g, const IndexArray& bones, const FloatArray& weights) {
                         g.setSkin(toBones(bones, "set_skin"), toWeights(weights, "set_skin"));
                     },
                     py::arg("bones"), py::arg("weights"),
                     "Four bones and four weights per particle, (N, 4) each: where skinning would take it.")
                .def("set_body", [](Garment& g, const FloatArray& positions, const IndexArray& indices, const IndexArray& bones, const FloatArray& weights, const std::optional<IndexArray>& regions) {
                         g.setBody(toVectors(positions, "set_body"), toTriangles(indices, "set_body"), toBones(bones, "set_body"), toWeights(weights, "set_body"),
                                   regions ? toMasks(*regions, "set_body") : std::vector<std::uint32_t>{});
                     },
                     py::arg("positions"), py::arg("indices"), py::arg("bones"), py::arg("weights"), py::arg("regions") = py::none(),
                     "The skinned body the garment is kept out of, in the bind pose, its triangles' outer sides "
                     "counter-clockwise. regions: a 32-bit mask per body point, for set_regions.")
                .def("set_regions", [](Garment& g, const IndexArray& masks) { g.setRegions(toMasks(masks, "set_regions")); },
                     py::arg("masks"),
                     "A 32-bit mask per particle: it is kept out of the parts of the body that share a bit with it, "
                     "each on its own (a sleeve out of its own arm only). Where two leave no room between them, the "
                     "lower bit wins.")
                .def("set_reach", [](Garment& g, const FloatArray& reach) { g.setReach(toFloats(reach)); }, py::arg("reach"),
                     "The farthest each particle may be from its skinned place, m, (N,). 0 holds it there; 0.05 to "
                     "begin with.")
                .def("set_layers", [](Garment& g, const IndexArray& masks) { g.setLayers(toMasks(masks, "set_layers")); },
                     py::arg("masks"),
                     "A 32-bit mask per particle: two that share a bit may lie closer together than params.layer.")
                // ── Fitting ───────────────────────────────────────────────
                .def("let_out", &Garment::letOut, py::arg("most") = 0.1f,
                     "Let the pattern out where it is tight as it lies now: what is stretched takes the length it "
                     "has, at most this share longer than it was cut. For a garment that has come to rest.")
                .def("wear_in", &Garment::wearIn, py::arg("folds") = 1.f, py::arg("take_in") = 0.f,
                     "Wear the garment in as it lies now: its folds come to rest nearer those it has (1: all the "
                     "way), and a length it does not fill is taken in, at most this share shorter than it was cut. "
                     "A sleeve cut for an arm held out stands off one that hangs until it is worn in.")
                // ── Stepping ──────────────────────────────────────────────
                .def("reset", &Garment::reset, "Lay the garment where skinning puts it at the next step.")
                .def("step", [](Garment& g, float dt, const Skeleton& skeleton) { g.step(dt, skeleton); },
                     py::arg("dt"), py::arg("skeleton"), py::call_guard<py::gil_scoped_release>(),
                     "Advance by dt seconds to the pose the skeleton's bones have now. Their world matrices must be "
                     "current: call update_matrix_world() first. A pose much farther from the last than anyone moves "
                     "is a new place, where the garment is laid on afresh.")
                .def("step", [](Garment& g, float dt, const FloatArray& bones) {
                         const auto M = toMatrices(bones);
                         const py::gil_scoped_release release;
                         g.step(dt, M);
                     },
                     py::arg("dt"), py::arg("bones"),
                     "The same from (B, 4, 4) matrices: each bone's world matrix times its inverse bind matrix, the "
                     "translation in the last column.");

        py::class_<GarmentSkin>(m, "GarmentSkin",
                                "The finer mesh that is drawn, with its thickness, seams and zips, carried by a Garment: each "
                                "vertex keeps its place over the triangle of the sheet nearest to it in the bind pose.")
                .def(py::init([](const Garment& g, const FloatArray& positions, const FloatArray& normals) {
                         const auto p = toVectors(positions, "GarmentSkin"), n = toVectors(normals, "GarmentSkin");
                         const py::gil_scoped_release release;
                         return std::make_unique<GarmentSkin>(g, p, n);
                     }),
                     py::arg("garment"), py::arg("positions"), py::arg("normals"),
                     "positions and normals: (V, 3) each, in the bind pose, where the garment's own positions are.")
                .def("vertex_count", &GarmentSkin::size)
                .def("write", [](const GarmentSkin& s, const Garment& g, BufferGeometry& geometry, const Vector3& shift) { s.write(g, geometry, shift); },
                     py::arg("garment"), py::arg("geometry"), py::arg("shift") = Vector3{},
                     "Write positions and normals into a geometry of the same vertices, for a mesh that stands at "
                     "`shift` in the world, unrotated and unscaled.")
                .def("arrays", [](const GarmentSkin& s, const Garment& g, const Vector3& shift) {
                         const auto n = static_cast<py::ssize_t>(s.size());
                         py::array_t<float> positions({n, py::ssize_t{3}}), normals({n, py::ssize_t{3}});
                         s.write(g, positions.mutable_data(), normals.mutable_data(), shift);
                         return py::make_tuple(std::move(positions), std::move(normals));
                     },
                     py::arg("garment"), py::arg("shift") = Vector3{},
                     "The same as two new (V, 3) float32 arrays: (positions, normals).");
    }

}// namespace threepp_py
