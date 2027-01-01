// Renderable objects and the Scene container.
#include "bindings.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/typing.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Hair.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/objects/Windscreen.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/River.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/SoftMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Downwash.hpp"
#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/HeightFog.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/Texture.hpp"

using namespace threepp;

namespace threepp_py {

    // What a `.material` property hands back, for the STUB'S benefit only.
    //
    // The object itself is still produced by material_to_py's
    // dynamic_pointer_cast chain, which is not an accident: concrete materials
    // derive from Material VIRTUALLY, so pybind11 must never be handed a
    // shared_ptr<Material> and asked to downcast it — it reinterprets the holder
    // and the virtual-base offset makes that pointer wrong. Casting the already
    // downcast shared_ptr<Concrete> is the safe form (see bind_materials.cpp).
    //
    // That returns py::object, which pybind11 annotates `typing.Any` — a type
    // checker then offers NO completion and checks nothing. Saying `Material`
    // gives back the fields every material shares (name, opacity, side, ...),
    // which the base carries for exactly this purpose, and `isinstance` narrows
    // to a concrete class for the rest (color, roughness, ...).
    using PyMaterial = py::typing::Optional<Material>;

    // A height, a level, a mask over a River's site as Python gives it: a number, a 2-D array spread over the site (rows
    // along z), or a function of numpy arrays, called once with the centres of the river's cells.
    static std::function<float(float, float)> river_field(const py::object& given, const char* name, const River::Site& site, bool mask = false) {
        if (given.is_none()) return {};
        using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
        if (py::isinstance<py::float_>(given) || py::isinstance<py::int_>(given)) {
            return [v = given.cast<float>()](float, float) { return v; };
        }
        Floats a;
        float  dx = site.cellSize, dz = site.cellSize;
        if (PyCallable_Check(given.ptr())) {
            if (!(dx > 0.f) || !(site.width > 0.f) || !(site.length > 0.f)) throw py::value_error("River: the site has no extent");
            // one tile more than the site needs: the river rounds its grid up to whole tiles
            const auto w = static_cast<py::ssize_t>(std::ceil(site.width / dx)) + 8, h = static_cast<py::ssize_t>(std::ceil(site.length / dz)) + 8;
            if (w * h > (py::ssize_t{1} << 28)) throw py::value_error("River: the site has too many cells");
            Floats x({h, w}), z({h, w});
            auto   xs = x.mutable_unchecked<2>(), zs = z.mutable_unchecked<2>();
            for (py::ssize_t j = 0; j < h; ++j) {
                for (py::ssize_t i = 0; i < w; ++i) {
                    xs(j, i) = site.x0 + (static_cast<float>(i) + 0.5f) * dx;
                    zs(j, i) = site.z0 + (static_cast<float>(j) + 0.5f) * dz;
                }
            }
            a = Floats::ensure(given(x, z));
            if (!a || a.ndim() != 2 || a.shape(0) != h || a.shape(1) != w) {
                PyErr_Clear();
                throw py::value_error(std::string("River: ") + name + "(x, z) must return an array of the shape of x");
            }
        } else {
            a = Floats::ensure(given);
            if (!a || a.ndim() != 2 || a.shape(0) < 1 || a.shape(1) < 1) {
                PyErr_Clear();
                throw py::value_error(std::string("River: ") + name + " must be a number, an array of shape (rows along z, columns along x) or a function of arrays x, z");
            }
            dx = site.width / static_cast<float>(a.shape(1));
            dz = site.length / static_cast<float>(a.shape(0));
        }
        const auto h = static_cast<int>(a.shape(0)), w = static_cast<int>(a.shape(1));
        auto       v = std::make_shared<std::vector<float>>(a.data(), a.data() + a.size());
        return [v, w, h, dx, dz, mask, x0 = site.x0, z0 = site.z0](float x, float z) {
            const float fx = std::clamp((x - x0) / dx - 0.5f, 0.f, static_cast<float>(w - 1)), fz = std::clamp((z - z0) / dz - 0.5f, 0.f, static_cast<float>(h - 1));
            const auto  at = [&](int i, int j) { return (*v)[static_cast<size_t>(std::min(j, h - 1)) * w + std::min(i, w - 1)]; };
            if (mask) return at(static_cast<int>(std::lround(fx)), static_cast<int>(std::lround(fz)));
            const int   i = static_cast<int>(fx), j = static_cast<int>(fz);
            const float u = fx - static_cast<float>(i), t = fz - static_cast<float>(j);
            return (at(i, j) * (1.f - u) + at(i + 1, j) * u) * (1.f - t) + (at(i, j + 1) * (1.f - u) + at(i + 1, j + 1) * u) * t;
        };
    }

    // Mesh/Points/Line derive from Object3D *virtually*. pybind11 mishandles
    // EVERY access that crosses that virtual base: inherited def_readwrite
    // members (writing std::string `name` corrupts the heap) and methods bound
    // via `&Object3D::method` or even a lambda taking `Object3D&` (the self
    // pointer is silently wrong). The only reliable access is through the
    // concrete type, so bind the whole Object3D surface on the virtual roots
    // with concrete (`T&` / `&T::field`) handlers. These shadow the broken
    // inherited bindings in the Python MRO. Non-virtual Object3D subclasses
    // (Scene/Group/cameras/lights/Sprite) use the base bindings directly, and
    // InstancedMesh/LineSegments inherit these via their non-virtual parent.
    template<class Cls>
    static void bind_object3d_api(Cls& c) {
        using T = typename Cls::type;
        c.def_readwrite("name", &T::name)
                .def_readwrite("position", &T::position)
                .def_readwrite("rotation", &T::rotation)
                .def_readwrite("quaternion", &T::quaternion)
                .def_readwrite("scale", &T::scale)
                .def_readwrite("up", &T::up)
                .def_readwrite("visible", &T::visible)
                .def_readwrite("cast_shadow", &T::castShadow)
                .def_readwrite("receive_shadow", &T::receiveShadow)
                .def_readwrite("frustum_culled", &T::frustumCulled)
                .def_readwrite("resident", &T::resident, kResidentDoc)
                .def_property("ray_shadow_distance", [](const T& o) { return o.rayShadowDistance(); },
                              [](T& o, float v) { o.setRayShadowDistance(v); }, kRayShadowDistanceDoc)
                .def_property("ray_shadow_from", [](const T& o) { return o.rayShadowFrom(); },
                              [](T& o, float v) { o.setRayShadowFrom(v); }, kRayShadowFromDoc)
                .def_property("ray_shadow_stand_in", [](const T& o) { return o.rayShadowStandIn(); },
                              [](T& o, bool v) { o.setRayShadowStandIn(v); }, kRayShadowStandInDoc)
                .def_property("ray_cast_shadow", [](const T& o) { return o.rayCastShadow(); },
                              [](T& o, std::optional<bool> v) { o.setRayCastShadow(v); }, kRayCastShadowDoc)
                .def_readwrite("render_order", &T::renderOrder)
                .def_readwrite("matrix_auto_update", &T::matrixAutoUpdate)
                .def_readwrite("layers", &T::layers)
                .def_property_readonly("id", [](const T& o) { return o.id; })
                .def_property_readonly("uuid", [](const T& o) { return o.uuid; })
                .def_property_readonly("parent", [](T& o) { return o.parent; }, py::return_value_policy::reference)
                .def_property_readonly("children", [](T& o) { return o.children; }, py::return_value_policy::reference)
                .def("add", [](T& self, const py::args& children) {
                    for (const auto& ch : children) self.add(as_object3d_or_null(ch));
                }, kAddDoc)
                .def("remove", [](T& self, const py::handle& child) { self.remove(*as_object3d(child)); }, py::arg("object"))
                .def("remove_from_parent", [](T& o) { o.removeFromParent(); })
                .def("clear", [](T& o) { o.clear(); })
                .def("rotate_x", [](T& o, float a) { o.rotateX(a); }, py::arg("angle"))
                .def("rotate_y", [](T& o, float a) { o.rotateY(a); }, py::arg("angle"))
                .def("rotate_z", [](T& o, float a) { o.rotateZ(a); }, py::arg("angle"))
                .def("rotate_on_axis", [](T& o, const Vector3& ax, float a) { o.rotateOnAxis(ax, a); }, py::arg("axis"), py::arg("angle"))
                .def("translate_x", [](T& o, float d) { o.translateX(d); }, py::arg("distance"))
                .def("translate_y", [](T& o, float d) { o.translateY(d); }, py::arg("distance"))
                .def("translate_z", [](T& o, float d) { o.translateZ(d); }, py::arg("distance"))
                .def("look_at", [](T& o, float x, float y, float z) { o.lookAt(x, y, z); }, py::arg("x"), py::arg("y"), py::arg("z"))
                .def("look_at", [](T& o, const Vector3& v) { o.lookAt(v); }, py::arg("vector"))
                .def("get_world_position", [](T& o) { Vector3 v; o.getWorldPosition(v); return v; })
                .def("get_world_direction", [](T& o) { Vector3 v; o.getWorldDirection(v); return v; })
                // World-space pose — mirrors the Object3D base bindings in bind_core.cpp
                // (must be kept in sync: this template shadows them for virtual-base
                // leaves Mesh/Points/Line). All refresh the world matrix first.
                .def("get_world_quaternion", [](T& o) { Quaternion q; o.getWorldQuaternion(q); return q; })
                .def("get_world_scale", [](T& o) { Vector3 v; o.getWorldScale(v); return v; })
                .def_property_readonly("matrix_world", [](T& o) { o.updateWorldMatrix(true, false); return *o.matrixWorld; })
                .def("local_to_world", [](T& o, Vector3 v) { o.localToWorld(v); return v; }, py::arg("vector"))
                .def("world_to_local", [](T& o, Vector3 v) { o.worldToLocal(v); return v; }, py::arg("vector"))
                .def("get_object_by_name", [](T& o, const std::string& n) { return node_to_py(o.getObjectByName(n), o); }, py::arg("name"))
                // The lambda takes T& so pybind extracts a correct self pointer;
                // the T& -> Object3D& upcast inside is plain C++ and safe.
                .def("get_user_data", [](const T& o, const std::string& key) { return user_data_string(o, key); }, py::arg("key"))
                .def("set_user_data", [](T& o, const std::string& key, const std::string& value) { set_user_data_string(o, key, value); },
                     py::arg("key"), py::arg("value"))
                .def("traverse", [](T& self, const std::function<void(py::object)>& cb) {
                    self.traverse([&cb](Object3D& o) { cb(py::cast(&o, py::return_value_policy::reference)); });
                }, py::arg("callback"))
                .def("update_matrix", [](T& o) { o.updateMatrix(); })
                .def("update_matrix_world", [](T& o, bool force) { o.updateMatrixWorld(force); }, py::arg("force") = false)
                .def("__repr__", [](const T& o) { return "<threepp." + o.type() + " name='" + o.name + "'>"; });
    }

    void init_objects(py::module_& m) {

        // ---- Mesh ------------------------------------------------------------
        auto mesh = py::class_<Mesh, Object3D, std::shared_ptr<Mesh>>(m, "Mesh");
        bind_object3d_api(mesh);
        mesh.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                    return Mesh::create(std::move(g), as_material(mat));
                }),
                 py::arg("geometry") = std::shared_ptr<BufferGeometry>{}, py::arg("material") = py::none())
                .def_property_readonly("geometry", &Mesh::geometry)
                .def_property_readonly("material", [](Mesh& self) { return PyMaterial(material_to_py(self.material())); })
                .def("set_geometry", &Mesh::setGeometry, py::arg("geometry").none(false))
                .def("set_material", [](Mesh& self, const py::object& mat) { self.setMaterial(as_material(mat)); }, py::arg("material"))
                .def("set_fade", &Mesh::setFade, py::arg("fade"), py::arg("complement") = false,
                     "Dithered LOD crossfade (Vulkan): draw this share of the mesh's pixels, 1 = all (the "
                     "default), 0 = none, through a per-frame screen-space dither the temporal resolve "
                     "blends. Crossfade two levels with fade f on the outgoing one and fade 1 - f, "
                     "complement=True, on the incoming one: together they cover every pixel exactly once. "
                     "Shadows and rays see one of the pair (the plain side while its fade >= 0.5). On an "
                     "InstancedMesh this applies to every instance until set_fade_at / set_fades.")
                .def_property_readonly("fade", &Mesh::fade, "The fade set_fade gave (1 = fully drawn).")
                .def_property_readonly("fade_complement", &Mesh::fadeComplement,
                                       "Whether set_fade picked the complementary dither pattern.");

        // ---- Sky ---------------------------------------------------------------
        // The Preetham daylight model (three.js's Sky). Its look is the six
        // uniforms of its ShaderMaterial, exposed here as properties since the
        // bindings carry no ShaderMaterial uniform map.
        {
            auto uniform = [](Sky& s, const char* name) -> Uniform& {
                return s.materialAs<ShaderMaterial>()->uniforms.at(name);
            };
            py::class_<Sky, Mesh, std::shared_ptr<Sky>>(
                    m, "Sky",
                    "The Preetham daylight model (three.js's Sky). On the GL renderer a dome the scene sits "
                    "in, shaded per pixel; on the Vulkan renderer the environment itself: the sky the camera "
                    "sees, the light the scene is lit by (and its sun, where the scene has no DirectionalLight), "
                    "baked from these properties each frame they change. A scene.environment outranks it.")
                    .def(py::init([]() { return Sky::create(); }))
                    .def_property(
                            "turbidity", [=](Sky& s) { return uniform(s, "turbidity").value<float>(); },
                            [=](Sky& s, float v) { uniform(s, "turbidity").value<float>() = v; },
                            "Haze: 2 is a clear sky, 10 a hazy one.")
                    .def_property(
                            "rayleigh", [=](Sky& s) { return uniform(s, "rayleigh").value<float>(); },
                            [=](Sky& s, float v) { uniform(s, "rayleigh").value<float>() = v; },
                            "Rayleigh scattering: the blue of the sky (1 = the model's).")
                    .def_property(
                            "mie_coefficient", [=](Sky& s) { return uniform(s, "mieCoefficient").value<float>(); },
                            [=](Sky& s, float v) { uniform(s, "mieCoefficient").value<float>() = v; },
                            "Mie scattering: the glow around the sun (0.005 = the model's).")
                    .def_property(
                            "mie_directional_g", [=](Sky& s) { return uniform(s, "mieDirectionalG").value<float>(); },
                            [=](Sky& s, float v) { uniform(s, "mieDirectionalG").value<float>() = v; },
                            "How tightly that glow hugs the sun, 0..1 (0.8 = the model's).")
                    .def_property(
                            "sun_position", [=](Sky& s) -> Vector3& { return uniform(s, "sunPosition").value<Vector3>(); },
                            [=](Sky& s, const Vector3& v) { uniform(s, "sunPosition").value<Vector3>().copy(v); },
                            py::return_value_policy::reference_internal,
                            "Where the sun stands, as a direction from the origin (its length does not matter); "
                            "copy a DirectionalLight's position here to keep the two in step.");
        }

        // ---- Windscreen ----------------------------------------------------------
        {
            py::class_<Windscreen, Mesh, std::shared_ptr<Windscreen>> ws(
                    m, "Windscreen",
                    "A car's windscreen seen from the seat: the glass, the rain on it and the wipers. "
                    "VulkanRenderer draws the pane after the temporal filter as a tint and each drop as a small "
                    "water lens over the finished picture (nothing behind the glass is traced, so the view out "
                    "stays as clean as with no glass); GLRenderer draws the pane only. The rain is simulated: "
                    "call step(dt, velocity) every frame before render(). Pane frame: +x right from the seat, "
                    "+y up the glass, +z toward the seat; place() puts it on the car's glass.");

            py::class_<Windscreen::Shape>(ws, "Shape", "The glass's outline and curvature, metres.")
                    .def(py::init<>())
                    .def_readwrite("width", &Windscreen::Shape::width, "The bottom edge.")
                    .def_readwrite("top_width", &Windscreen::Shape::topWidth, "The top edge.")
                    .def_readwrite("height", &Windscreen::Shape::height, "Bottom edge to top edge, along the glass.")
                    .def_readwrite("corner_radius", &Windscreen::Shape::cornerRadius)
                    .def_readwrite("bend_radius", &Windscreen::Shape::bendRadius, "Across the glass; 0 = flat.")
                    .def_readwrite("bend_radius_y", &Windscreen::Shape::bendRadiusY, "Along the glass; 0 = flat.");

            py::class_<Windscreen::Rain>(ws, "Rain")
                    .def(py::init<>())
                    .def_readwrite("rate", &Windscreen::Rain::rate,
                                   "mm/h at the ground: 1 drizzle, 4 moderate, 10+ heavy; 0 = dry.")
                    .def_readwrite("wind", &Windscreen::Rain::wind, "World m/s the rain drifts with.")
                    .def_readwrite("smallest", &Windscreen::Rain::smallest,
                                   "mm: lighter drops are not simulated.")
                    .def_readwrite("drip", &Windscreen::Rain::drip,
                                   "Canopy drip, mm/h: rain that reaches the road as drops shed from the branches "
                                   "overhead, far larger than raindrops. 0 in the open.")
                    .def_readwrite("drip_size", &Windscreen::Rain::dripSize, "The drips' median diameter, mm.");

            py::class_<Windscreen::Surface>(ws, "Surface")
                    .def(py::init<>())
                    .def_readwrite("contact_angle", &Windscreen::Surface::contactAngle,
                                   "Degrees a resting drop meets the glass at: clean ~30, road film 60-80, "
                                   "rain repellent 100+.")
                    .def_readwrite("hysteresis", &Windscreen::Surface::hysteresis,
                                   "cos(receding) - cos(advancing): how hard the glass pins a drop.")
                    .def_readwrite("airflow", &Windscreen::Surface::airflow,
                                   "Share of the car's speed the air keeps at the glass.")
                    .def_readwrite("humidity", &Windscreen::Surface::humidity, "How slowly the glass dries.");

            py::class_<Windscreen::Wiper>(ws, "Wiper",
                                          "An arm turning about `pivot` (pane-local metres); the blade is its "
                                          "outer blade_length. Angles in radians, 0 along +x, CCW positive.")
                    .def(py::init<>())
                    .def_readwrite("pivot", &Windscreen::Wiper::pivot)
                    .def_readwrite("length", &Windscreen::Wiper::length)
                    .def_readwrite("blade_length", &Windscreen::Wiper::bladeLength)
                    .def_readwrite("park_angle", &Windscreen::Wiper::parkAngle)
                    .def_readwrite("sweep", &Windscreen::Wiper::sweep, "Negative = clockwise.")
                    .def_readwrite("period", &Windscreen::Wiper::period, "Seconds per stroke out and back.")
                    .def_readwrite("pause", &Windscreen::Wiper::pause, "Seconds parked between strokes.")
                    .def_readwrite("on", &Windscreen::Wiper::on)
                    .def_readwrite("drawn", &Windscreen::Wiper::drawn,
                                   "Build a blade and arm mesh (False for a car model that animates its own "
                                   "from wiper_angle()).");

            ws.def(py::init([](const Windscreen::Shape& s) { return Windscreen::create(s); }),
                   py::arg("shape") = Windscreen::Shape{})
                    .def("place", &Windscreen::place, py::arg("bottom_centre"), py::arg("top_centre"),
                         py::arg("right"),
                         "Put the pane's frame on the car's glass: the middle of its bottom edge, the middle of "
                         "its top edge and the car's right, in the coordinates of the object it is added to.")
                    .def_property(
                            "shape", [](const Windscreen& w) { return w.shape(); }, &Windscreen::setShape,
                            "Assign a whole Shape to change it (rebuilds the glass and the wipers).")
                    .def_readwrite("rain", &Windscreen::rain)
                    .def_readwrite("surface", &Windscreen::surface)
                    .def_property(
                            "wipers", [](const Windscreen& w) { return w.wipers; },
                            [](Windscreen& w, const std::vector<Windscreen::Wiper>& v) { w.wipers = v; },
                            "A copy: change it and assign it back.")
                    .def_readwrite("tint", &Windscreen::tint, "What the glass lets through (a factor on the picture).")
                    .def_readwrite("cabin", &Windscreen::cabin,
                                   "What a drop's rim shows past the critical angle (a picture value).")
                    .def_readwrite("drop_blur", &Windscreen::dropBlur, "Extra blur on what drops show, mip levels.")
                    .def_readwrite("max_drops", &Windscreen::maxDrops)
                    .def("step", &Windscreen::step, py::arg("dt"), py::arg("velocity"), py::call_guard<py::gil_scoped_release>(),
                         "Advance the water and wipers by dt seconds; velocity = the glass's world velocity "
                         "(the car's), m/s. Call after the car is moved for the frame. Several panes can be "
                         "stepped at once, a thread to each.")
                    .def("splash", &Windscreen::splash, py::arg("centre"), py::arg("size"), py::arg("velocity"),
                         py::arg("litres"), py::arg("seconds") = 0.2f,
                         "Water thrown at the glass: `litres` land within `seconds` over an ellipse of half axes "
                         "`size` round `centre` and run on along the glass at about `velocity` (pane-local metres "
                         "and m/s). It lies as a film the air drives and the wipers plough, and breaks up into drops.")
                    .def("film_depth", &Windscreen::filmDepth, py::arg("x"), py::arg("y"),
                         "The depth of the film of water at (x, y), metres.")
                    .def("clear", &Windscreen::clear, "Dry glass, wipers parked.")
                    .def("set_seed", &Windscreen::setSeed, py::arg("seed"))
                    .def("wiper_angle", &Windscreen::wiperAngle, py::arg("i"))
                    .def("surface_z", &Windscreen::surfaceZ, py::arg("x"), py::arg("y"))
                    .def("outline", &Windscreen::outline, py::arg("x"), py::arg("y"),
                         "Signed distance to the outline, metres (negative inside).")
                    .def_property_readonly("drop_count", [](const Windscreen& w) { return w.drops().size(); })
                    .def_property_readonly("water", &Windscreen::water, "Litres on the glass.")
                    .def_property_readonly(
                            "drops",
                            [](const Windscreen& w) {
                                const auto& d = w.drops();
                                py::array_t<float> a({static_cast<py::ssize_t>(d.size()), py::ssize_t(8)});
                                if (!d.empty()) std::memcpy(a.mutable_data(), d.data(), d.size() * sizeof(Windscreen::Drop));
                                return a;
                            },
                            "(N, 8) float32: x, y, radius, elongation, dir_x, dir_y, speed, age (metres, m/s, s).");
        }

        // ---- Bone / Skeleton / SkinnedMesh -----------------------------------
        // Registering these lets pybind11's RTTI downcast hand back a glTF
        // character's meshes as SkinnedMesh (an isinstance of Mesh, so
        // .material/.geometry work) and its joints as Bone. Bone is a plain
        // non-virtual Object3D subclass (like Group): the base bindings apply.
        py::class_<Bone, Object3D, std::shared_ptr<Bone>>(m, "Bone")
                .def(py::init(&Bone::create));

        py::class_<Skeleton, std::shared_ptr<Skeleton>>(m, "Skeleton")
                .def(py::init([](const std::vector<std::shared_ptr<Bone>>& bones, const std::vector<Matrix4>& boneInverses) {
                         return Skeleton::create(bones, boneInverses);
                     }),
                     py::arg("bones"), py::arg("bone_inverses") = std::vector<Matrix4>{},
                     "A skeleton over `bones`. Without `bone_inverses` they are computed from the "
                     "bones' current world matrices (the bind pose).")
                // Copies: mutating the returned lists does not touch the skeleton.
                .def_property_readonly("bones", [](const Skeleton& s) { return s.bones; },
                                       "The bones, in skin-joint order (a copy of the list; the Bone objects are shared).")
                .def_property_readonly("bone_inverses", [](const Skeleton& s) { return s.boneInverses; },
                                       "Inverse bind matrices, one per bone (a copy).")
                .def_property_readonly("uuid", &Skeleton::uuid)
                .def("get_bone_by_name", [](Skeleton& s, const std::string& name) -> std::shared_ptr<Bone> {
                    for (const auto& b : s.bones) {
                        if (b && b->name == name) return b;
                    }
                    return nullptr;
                }, py::arg("name"), "The first bone named `name`, or None.")
                .def("calculate_inverses", &Skeleton::calculateInverses,
                     "Recompute bone_inverses from the bones' current world matrices.")
                .def("pose", &Skeleton::pose, "Move every bone back to its bind pose.")
                .def("update", &Skeleton::update, "Recompute the bone matrices the skinning reads.");

        py::enum_<SkinnedMesh::BindMode>(m, "SkinnedMeshBindMode")
                .value("ATTACHED", SkinnedMesh::BindMode::Attached)
                .value("DETACHED", SkinnedMesh::BindMode::Detached);

        // SkinnedMesh inherits Mesh's concrete Object3D API via its non-virtual
        // Mesh parent (same as InstancedMesh).
        auto skinned = py::class_<SkinnedMesh, Mesh, std::shared_ptr<SkinnedMesh>>(m, "SkinnedMesh");
        skinned.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                        return SkinnedMesh::create(std::move(g), as_material(mat));
                    }),
                    py::arg("geometry"), py::arg("material"),
                    "A mesh deformed by a Skeleton. The geometry needs skinIndex and skinWeight "
                    "(4 per vertex); call bind() with a skeleton before rendering.")
                .def_property_readonly("skeleton", [](const SkinnedMesh& s) { return s.skeleton; },
                                       "The bound Skeleton, or None before bind().")
                .def_property_readonly("bind_matrix", [](const SkinnedMesh& s) { return s.bindMatrix; },
                                       "The mesh's world matrix at bind time (a copy; set it through bind()).")
                .def_property_readonly("bind_matrix_inverse", [](const SkinnedMesh& s) { return s.bindMatrixInverse; },
                                       "Inverse of bind_matrix (a copy).")
                .def_readwrite("bind_mode", &SkinnedMesh::bindMode,
                               "ATTACHED (default): the skin follows the mesh's own transform; "
                               "DETACHED: the bind matrix is held fixed.")
                // The C++ methods dereference the skeleton / skinWeight
                // attribute unchecked; raise instead of crashing the interpreter.
                .def("bind", [](SkinnedMesh& s, const std::shared_ptr<Skeleton>& skeleton, const std::optional<Matrix4>& bindMatrix) {
                    if (!skeleton) throw py::value_error("SkinnedMesh.bind: skeleton is None");
                    s.bind(skeleton, bindMatrix);
                }, py::arg("skeleton"), py::arg("bind_matrix") = py::none(),
                   "Bind `skeleton`. Without `bind_matrix` the mesh's current world matrix is used and "
                   "the skeleton's inverses are recomputed.")
                .def("pose", [](SkinnedMesh& s) {
                    if (!s.skeleton) throw py::value_error("SkinnedMesh.pose: no skeleton bound");
                    s.pose();
                }, "Move the skeleton back to its bind pose.")
                .def("normalize_skin_weights", [](SkinnedMesh& s) {
                    const auto g = s.geometry();
                    if (!g || !g->getAttribute<float>("skinWeight")) {
                        throw py::value_error("SkinnedMesh.normalize_skin_weights: the geometry has no float skinWeight attribute");
                    }
                    s.normalizeSkinWeights();
                }, "Scale each vertex's four skin weights to sum to 1.");

        // ---- Group -----------------------------------------------------------
        py::class_<Group, Object3D, std::shared_ptr<Group>>(m, "Group")
                .def(py::init(&Group::create));

        // ---- LOD -------------------------------------------------------------
        py::class_<LOD, Object3D, std::shared_ptr<LOD>>(m, "LOD",
                                                        "Shows one of its levels by the distance to the camera. The renderers "
                                                        "choose it, unless auto_update is off.")
                .def(py::init(&LOD::create))
                .def("add_level", [](LOD& l, const py::handle& object, float distance, float hysteresis) { l.addLevel(as_object3d(object), distance, hysteresis); },
                     py::arg("object"), py::arg("distance") = 0.f, py::arg("hysteresis") = 0.f,
                     "Show `object` from `distance` on. hysteresis, a fraction of that distance, keeps the level until the "
                     "camera is that much nearer than where it came in.")
                .def_property_readonly("distances", [](const LOD& l) {
                    std::vector<float> out;
                    for (const auto& level : l.getLevels()) out.push_back(level.distance);
                    return out;
                }, "Where each level begins; children holds their objects.")
                .def_property_readonly("current_level", &LOD::getCurrentLevel)
                .def_readwrite("auto_update", &LOD::autoUpdate)
                .def("update", [](LOD& l, const py::handle& camera) {
                    auto* c = dynamic_cast<Camera*>(as_object3d(camera).get());
                    if (!c) throw py::type_error("LOD.update: takes a camera");
                    l.update(*c);
                }, py::arg("camera"), "Choose the level for this camera now.");

        // ---- InstanceSway (InstancedMesh.sway, Scene.wind) --------------------
        const auto vector3Of = [](const py::object& v) {
            if (py::isinstance<Vector3>(v)) return v.cast<Vector3>();
            const auto s = v.cast<std::array<float, 3>>();
            return Vector3(s[0], s[1], s[2]);
        };
        py::class_<InstanceSway>(m, "InstanceSway",
                                 "How an InstancedMesh's instances lean with scene.wind: a shear about each "
                                 "instance's foot, so the foot stays put and the rest moves in proportion to its "
                                 "height. The same motion on both renderers (on Vulkan the rays see it too); the "
                                 "instance matrices keep the rest pose.")
                .def(py::init([vector3Of](float lean, float flutter, float flutterHz, const py::object& pivot) {
                         InstanceSway s{lean, flutter, flutterHz, {}};
                         if (!pivot.is_none()) s.pivot = vector3Of(pivot);
                         return s;
                     }),
                     py::arg("lean") = 0.f, py::arg("flutter") = 0.f, py::arg("flutter_hz") = 1.f,
                     py::arg("pivot") = py::none())
                .def_readwrite("lean", &InstanceSway::lean,
                               "Sideways travel per metre of height above the foot, in a gust.")
                .def_readwrite("flutter", &InstanceSway::flutter, "Each instance's own quiver, per metre of height.")
                .def_readwrite("flutter_hz", &InstanceSway::flutterHz, "The quiver's rate; each instance draws its own near it.")
                .def_property("pivot", [](InstanceSway& s) -> Vector3& { return s.pivot; },
                              [vector3Of](InstanceSway& s, const py::object& v) { s.pivot = vector3Of(v); },
                              py::return_value_policy::reference_internal,
                              "The foot in the geometry's frame. Parts of one plant given the same foot sway as one.");

        // ---- InstancedMesh ---------------------------------------------------
        // InstancedMesh inherits Mesh's concrete Object3D API (Mesh is a
        // non-virtual base of InstancedMesh, so that access is safe).
        auto inst = py::class_<InstancedMesh, Mesh, std::shared_ptr<InstancedMesh>>(m, "InstancedMesh");
        inst.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat, size_t count) {
                    return InstancedMesh::create(std::move(g), as_material(mat), count);
                }),
                 py::arg("geometry"), py::arg("material"), py::arg("count"))
                .def_property("sway",
                              [](InstancedMesh& im) -> InstanceSway* { return im.sway ? &*im.sway : nullptr; },
                              [](InstancedMesh& im, const std::optional<InstanceSway>& s) { im.sway = s; },
                              py::return_value_policy::reference_internal,
                              "An InstanceSway to make the instances lean with scene.wind, or None (the default).")
                .def_property("bounding_sphere",
                              [](const InstancedMesh& im) -> py::object {
                                  if (!im.boundingSphere) return py::none();
                                  return py::make_tuple(im.boundingSphere->center, im.boundingSphere->radius);
                              },
                              [](InstancedMesh& im, const std::optional<std::pair<Vector3, float>>& s) {
                                  if (s) im.boundingSphere = Sphere(s->first, s->second);
                                  else im.boundingSphere.reset();
                              },
                              "(centre, radius) of a sphere round all the instances, in the mesh's frame, or None. "
                              "GLRenderer culls the whole mesh by it. None: it is worked out at the next render, from "
                              "where the instances are then, and kept. Set it, or set None again, when instances move "
                              "out of it.")
                .def_property_readonly("count", &InstancedMesh::count)
                .def("set_count", [](InstancedMesh& im, size_t count) {
                    const size_t capacity = im.instanceMatrix()->array().size() / 16;
                    if (count > capacity) {
                        throw py::value_error("set_count: " + std::to_string(count) +
                                              " exceeds the instance capacity " + std::to_string(capacity));
                    }
                    im.setCount(count);
                }, py::arg("count"),
                     "Draw the first `count` instances; ValueError past the instance capacity. Within the capacity the mesh was created with (Vulkan) "
                     "this is a slot edit, not a structural rebuild, but it still walks the scene: fine on "
                     "events, too dear every frame on a large scene; a pool that grows and shrinks often keeps "
                     "a high-water count and parks the unused instances out of sight instead.")
                .def("set_matrix_at", &InstancedMesh::setMatrixAt, py::arg("index"), py::arg("matrix"))
                .def("set_matrices", [](InstancedMesh& im, const py::array& matrices, size_t offset, bool placed) {
                    const auto dt = matrices.dtype();
                    if (dt.kind() != 'f' || (dt.itemsize() != 4 && dt.itemsize() != 8)) {
                        throw py::value_error("set_matrices: matrices must be float32 or float64");
                    }
                    const bool flat = matrices.ndim() == 2 && matrices.shape(1) == 16;
                    const bool square = matrices.ndim() == 3 && matrices.shape(1) == 4 && matrices.shape(2) == 4;
                    if (!flat && !square) {
                        throw py::value_error("set_matrices: matrices must have shape (N, 16) or (N, 4, 4)");
                    }
                    const auto n = static_cast<size_t>(matrices.shape(0));
                    auto& dst = im.instanceMatrix()->array();
                    const size_t capacity = dst.size() / 16;
                    if (offset > capacity || n > capacity - offset) {
                        throw py::value_error("set_matrices: offset + N = " + std::to_string(offset + n) +
                                              " exceeds the instance capacity " + std::to_string(capacity));
                    }
                    // One contiguous float32 view (a no-op for a C-contiguous float32 input).
                    const auto src = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(matrices);
                    const float* s = src.data();
                    float* d = dst.data() + offset * 16;
                    if (flat) {
                        std::copy_n(s, n * 16, d);
                    } else {
                        // M[row, col] row-major -> Matrix4.elements column-major.
                        for (size_t i = 0; i < n; ++i, s += 16, d += 16) {
                            for (int r = 0; r < 4; ++r) {
                                for (int c = 0; c < 4; ++c) d[c * 4 + r] = s[r * 4 + c];
                            }
                        }
                    }
                    if (n == 0) im.instanceMatrix()->needsUpdate();
                    else im.markMatrixRows(offset, n, placed);
                }, py::arg("matrices"), py::arg("offset") = 0, py::arg("placed") = false,
                   "Write N instance matrices in one call: instances offset .. offset+N-1. matrices is a "
                   "float32/float64 numpy array, shape (N, 16) in Matrix4.elements order (column-major, "
                   "what get_matrix_at(i).elements() holds) or (N, 4, 4) conventional row-major M[row, col] "
                   "(transposed on copy). Marks the instance matrix for re-upload, which set_matrix_at "
                   "does not, and records the rows written so a renderer refreshes only those. placed=True: "
                   "these rows now hold other objects than before (a pool's slots handed on, or parked out of "
                   "sight), not moved ones: no motion vectors, no moving-object history resets for them. "
                   "Raises ValueError on a bad shape/dtype or offset + N past the instance capacity.")
                .def("get_matrix_at", [](InstancedMesh& im, size_t i) {
                    Matrix4 mtx;
                    im.getMatrixAt(i, mtx);
                    return mtx;
                }, py::arg("index"))
                .def("set_color_at", &InstancedMesh::setColorAt, py::arg("index"), py::arg("color"))
                .def("get_color_at", [](InstancedMesh& im, size_t i) {
                    Color c;
                    im.getColorAt(i, c);
                    return c;
                }, py::arg("index"),
                   "The instance's colour. Raises before any set_color_at / set_colors (no instance colours).")
                .def("set_colors", [](InstancedMesh& im, const py::array& colors, size_t offset) {
                    const auto dt = colors.dtype();
                    if (dt.kind() != 'f' || (dt.itemsize() != 4 && dt.itemsize() != 8)) {
                        throw py::value_error("set_colors: colors must be float32 or float64");
                    }
                    if (colors.ndim() != 2 || colors.shape(1) != 3) {
                        throw py::value_error("set_colors: colors must have shape (N, 3)");
                    }
                    const auto n = static_cast<size_t>(colors.shape(0));
                    const size_t capacity = im.instanceMatrix()->array().size() / 16;
                    if (offset > capacity || n > capacity - offset) {
                        throw py::value_error("set_colors: offset + N = " + std::to_string(offset + n) +
                                              " exceeds the instance capacity " + std::to_string(capacity));
                    }
                    // One contiguous float32 view (a no-op for a C-contiguous float32 input).
                    const auto src = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(colors);
                    im.setColors(offset, n, src.data());
                }, py::arg("colors"), py::arg("offset") = 0,
                   "Write N instance colours in one call: instances offset .. offset+N-1. colors is a "
                   "float32/float64 numpy array of shape (N, 3), the r, g, b each set_color_at's Color "
                   "holds. Marks the instance colours for upload once, which set_color_at does not. "
                   "Raises ValueError on a bad shape/dtype or offset + N past the instance capacity.")
                .def("instance_matrix_needs_update", [](InstancedMesh& im) { im.instanceMatrix()->needsUpdate(); })
                .def("instance_color_needs_update", [](InstancedMesh& im) {
                    if (auto* c = im.instanceColor()) c->needsUpdate();
                })
                .def("set_fade_at", &InstancedMesh::setFadeAt, py::arg("index"), py::arg("fade"),
                     py::arg("complement") = false,
                     "Mesh.set_fade for one instance. The first call gives every instance its own fade "
                     "(all fully drawn), which then replaces the mesh-wide set_fade. Marks the fades for "
                     "upload.")
                .def("set_fades", [](InstancedMesh& im, const py::array& fades, size_t offset, const py::object& complement) {
                    if (fades.dtype().kind() != 'f' && fades.dtype().kind() != 'i' && fades.dtype().kind() != 'u') {
                        throw py::value_error("set_fades: fades must be a numeric array");
                    }
                    const auto f = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(fades);
                    if (!f || f.ndim() != 1) throw py::value_error("set_fades: fades must have shape (N,)");
                    const auto n = static_cast<size_t>(f.shape(0));
                    const size_t capacity = im.instanceMatrix()->array().size() / 16;
                    if (offset > capacity || n > capacity - offset) {
                        throw py::value_error("set_fades: offset + N = " + std::to_string(offset + n) +
                                              " exceeds the instance capacity " + std::to_string(capacity));
                    }
                    if (py::isinstance<py::bool_>(complement)) {
                        // One flag for the whole run: no per-instance array to build.
                        if (complement.cast<bool>()) {
                            const auto all = std::make_unique<bool[]>(n);
                            std::fill_n(all.get(), n, true);
                            im.setFades(offset, n, f.data(), all.get());
                        } else {
                            im.setFades(offset, n, f.data(), nullptr);
                        }
                        return;
                    }
                    const auto c = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(complement);
                    if (!c || c.ndim() != 1 || static_cast<size_t>(c.shape(0)) != n) {
                        throw py::value_error("set_fades: complement must be a bool or a bool array of shape (N,)");
                    }
                    im.setFades(offset, n, f.data(), c.data());
                }, py::arg("fades"), py::arg("offset") = 0, py::arg("complement") = false,
                   "Fades for instances offset .. offset+N-1 in one call (Mesh.set_fade per instance). fades "
                   "is a numpy array of shape (N,), values in [0, 1]; complement a bool for the whole run or "
                   "a bool array of shape (N,). Marks the fades for upload. Raises ValueError on a bad "
                   "shape or offset + N past the instance capacity.")
                .def("get_fade_at", &InstancedMesh::getFadeAt, py::arg("index"),
                     "The instance's fade (the mesh-wide one before any set_fade_at / set_fades).")
                .def("get_fade_complement_at", &InstancedMesh::getFadeComplementAt, py::arg("index"));

        // ---- GrassMesh -------------------------------------------------------
        // Mesh subclass whose vertices are GPU wind-displaced by the Vulkan path
        // tracer's grass-wind compute pass (GL sways it in the vertex shader of
        // a built-in material). Inherits Mesh's concrete Object3D API via its non-virtual
        // Mesh parent (same as InstancedMesh). The geometry must be ONE merged
        // blade field carrying a per-vertex float "heightFrac" attribute (0 at a
        // blade's base, 1 at its tip) that drives the wind sway weighting.
        auto grass = py::class_<GrassMesh, Mesh, std::shared_ptr<GrassMesh>>(m, "GrassMesh");
        grass.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                      return GrassMesh::create(std::move(g), as_material(mat));
                  }),
                  py::arg("geometry"), py::arg("material"))
                .def_property("wind_strength",
                              [](GrassMesh& g) { return g.params.windStrength; },
                              [](GrassMesh& g, float v) { g.params.windStrength = v; })
                .def_property("wind_dir",
                              [](GrassMesh& g) -> Vector2& { return g.params.windDir; },
                              [](GrassMesh& g, const Vector2& v) { g.params.windDir = v; },
                              py::return_value_policy::reference_internal)
                .def_property("time",
                              [](GrassMesh& g) { return g.params.time; },
                              [](GrassMesh& g, float v) { g.params.time = v; },
                              "Animation clock (seconds); set per frame to advance the wind.")
                .def_property("max_anim_distance",
                              [](GrassMesh& g) { return g.params.maxAnimDistance; },
                              [](GrassMesh& g, float v) { g.params.maxAnimDistance = v; },
                              "Vulkan: the wind and its BLAS refit freeze once the camera is farther than this (m) "
                              "from the field's box; the blades hold their pose. 0 (default) = always animate. A "
                              "field a downwash jet reaches is never frozen.")
                .def_property("blade_height",
                              [](GrassMesh& g) { return g.params.bladeHeight; },
                              [](GrassMesh& g, float v) { g.params.bladeHeight = v; },
                              "The blades' height (local m) the rotor downwash bends them by (VulkanRenderer."
                              "downwash). 0 (default) = estimated from the geometry, the slope of y over heightFrac.");

        // ---- SoftMesh --------------------------------------------------------
        // A Mesh of soft flesh (objects/SoftMesh.hpp). The colliders are added one by one: a list handed to Python
        // would be a copy, and writing into it would do nothing.
        auto soft = py::class_<SoftMesh, Mesh, std::shared_ptr<SoftMesh>>(m, "SoftMesh",
                "A mesh of soft, elastic flesh: its surface is filled with a cage of tetrahedra (or, hollow, a skin of "
                "them) and simulated, on the GPU inside the frame by VulkanRenderer and on the CPU by the others. The "
                "geometry is the shape at rest; its float attribute \"part\" numbers separate bodies. The simulation "
                "runs in the mesh's own frame: leave the mesh at identity, say where the body starts with place(), "
                "hold it with pin(), and call step(dt) every frame before rendering.");
        py::class_<SoftMesh::Muscle>(soft, "Muscle",
                "Makes the body bend itself: the curvature u metres along `axis` from `origin` is "
                "curvature * cos(phase - wave_number * u), toward `side`. In the geometry's own coordinates.")
                .def_readwrite("origin", &SoftMesh::Muscle::origin)
                .def_readwrite("axis", &SoftMesh::Muscle::axis)
                .def_readwrite("side", &SoftMesh::Muscle::side)
                .def_readwrite("curvature", &SoftMesh::Muscle::curvature)
                .def_readwrite("wave_number", &SoftMesh::Muscle::waveNumber)
                .def_readwrite("phase", &SoftMesh::Muscle::phase)
                .def_readwrite("stiffness", &SoftMesh::Muscle::stiffness, "Pa, on top of youngs_modulus: a muscle that pulls is hard.");
        const auto addCollider = [](SoftMesh& s, SoftMesh::Collider::Shape shape, const Vector3& a, const Vector3& b, float radius, float friction, int frame) {
            SoftMesh::Collider c;
            c.shape    = shape;
            c.a        = a;
            c.b        = b;
            c.radius   = radius;
            c.friction = friction;
            c.frame    = frame;
            s.colliders.push_back(c);
        };
        const auto param = [&soft](const char* name, auto field, const char* doc) {
            using T = std::remove_reference_t<decltype(std::declval<SoftMesh::Params&>().*field)>;
            soft.def_property(name, [field](const SoftMesh& s) { return s.params.*field; }, [field](SoftMesh& s, T v) { s.params.*field = v; }, doc);
        };
        soft.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat, int cells, bool hollow, float youngsModulus, float poissonRatio,
                             float density, float viscosity, float damping, float drag, int iterations, float maxSubstep, bool partContact,
                             std::function<float(const Vector3&)> firmness, float rolling, const py::object& inside,
                             std::function<Vector2(const Vector3&)> insideUv, float friction) {
                     SoftMesh::Params p;
                     p.cells         = cells;
                     p.hollow        = hollow;
                     p.youngsModulus = youngsModulus;
                     p.poissonRatio  = poissonRatio;
                     p.density       = density;
                     p.viscosity     = viscosity;
                     p.damping       = damping;
                     p.drag          = drag;
                     p.iterations    = iterations;
                     p.maxSubstep    = maxSubstep;
                     p.partContact   = partContact;
                     p.firmness      = std::move(firmness);
                     p.rolling       = rolling;
                     if (!inside.is_none()) p.inside = as_material(inside);
                     p.insideUv      = std::move(insideUv);
                     p.friction      = friction;
                     return SoftMesh::create(g, as_material(mat), p);
                 }),
                 py::arg("geometry"), py::arg("material"), py::arg("cells") = 12, py::arg("hollow") = false, py::arg("youngs_modulus") = 2.5e4f,
                 py::arg("poisson_ratio") = 0.47f, py::arg("density") = 1000.f, py::arg("viscosity") = 0.002f, py::arg("damping") = 2.f,
                 py::arg("drag") = 0.f, py::arg("iterations") = 3, py::arg("max_substep") = 1.f / 480.f, py::arg("part_contact") = false,
                 py::arg("firmness") = py::none(), py::arg("rolling") = 0.f, py::arg("inside") = py::none(), py::arg("inside_uv") = py::none(),
                 py::arg("friction") = 0.35f,
                 "firmness(point at rest) says how many times stiffer than youngs_modulus the material is there: bone in flesh, which no muscle bends.\n\n"
                 "With an `inside` material the body can be cut: add_blade(), then move the blade's frame through it. The pieces are parts of the "
                 "body, touch one another with `friction`, and show the inside material where they were cut. inside_uv(point at rest) places its "
                 "maps; without it a cut face is laid flat, in metres.")
                .def_readwrite("gravity", &SoftMesh::gravity)
                .def_readwrite("wind", &SoftMesh::wind, "The air's velocity (m/s), which `drag` pulls the body toward.")
                .def_property_readonly("muscles", [](py::object self) {
                         py::list out;
                         for (auto& muscle : self.cast<SoftMesh&>().muscles) out.append(py::cast(&muscle, py::return_value_policy::reference_internal, self));
                         return out;
                     }, "One for each part. Live: soft.muscles[0].curvature = 3.")
                .def_property_readonly("cells", [](const SoftMesh& s) { return s.params.cells; })
                .def_property_readonly("hollow", [](const SoftMesh& s) { return s.params.hollow; })
                .def("add_plane", [addCollider](SoftMesh& s, const Vector3& point, const Vector3& normal, float friction, int frame) { addCollider(s, SoftMesh::Collider::Shape::Plane, point, normal, 0.f, friction, frame); },
                     py::arg("point"), py::arg("normal"), py::arg("friction") = 0.4f, py::arg("frame") = -1,
                     "Keeps the body on the side of a plane its normal points to. As for every collider: `frame` is what it is attached to (add_frame), in whose coordinates it is given.")
                .def("add_sphere", [addCollider](SoftMesh& s, const Vector3& center, float radius, float friction, int frame) { addCollider(s, SoftMesh::Collider::Shape::Sphere, center, {0.f, 1.f, 0.f}, radius, friction, frame); },
                     py::arg("center"), py::arg("radius"), py::arg("friction") = 0.4f, py::arg("frame") = -1)
                .def("add_capsule", [addCollider](SoftMesh& s, const Vector3& a, const Vector3& b, float radius, float friction, int frame) { addCollider(s, SoftMesh::Collider::Shape::Capsule, a, b, radius, friction, frame); },
                     py::arg("a"), py::arg("b"), py::arg("radius"), py::arg("friction") = 0.4f, py::arg("frame") = -1)
                .def("add_box", [addCollider](SoftMesh& s, const Vector3& center, const Vector3& halfExtents, float radius, float friction, int frame) { addCollider(s, SoftMesh::Collider::Shape::Box, center, halfExtents, radius, friction, frame); },
                     py::arg("center"), py::arg("half_extents"), py::arg("radius") = 0.f, py::arg("friction") = 0.4f, py::arg("frame") = -1, "`radius` rounds its edges.")
                .def("clear_colliders", [](SoftMesh& s) { s.colliders.clear(); })
                .def_property_readonly("collider_count", [](const SoftMesh& s) { return s.colliders.size(); })
                .def("add_blade", [](SoftMesh& s, const Vector3& a, const Vector3& b, const Vector3& back, float height, float thickness, float bevel, float friction, int frame) {
                         SoftMesh::Blade blade;
                         blade.a         = a;
                         blade.b         = b;
                         blade.back      = back;
                         blade.height    = height;
                         blade.thickness = thickness;
                         blade.bevel     = bevel;
                         blade.friction  = friction;
                         blade.frame     = frame;
                         s.blades.push_back(blade);
                     }, py::arg("a") = Vector3(0.f, 0.f, -0.1f), py::arg("b") = Vector3(0.f, 0.f, 0.1f), py::arg("back") = Vector3(0.f, 1.f, 0.f),
                     py::arg("height") = 0.08f, py::arg("thickness") = 0.002f, py::arg("bevel") = 0.005f, py::arg("friction") = 0.1f, py::arg("frame") = -1,
                     "A blade for a body made with an `inside`: a straight edge from a to b and the flat behind it, toward `back`. It cuts where its "
                     "edge moves forward. Move it with set_frame(frame, pose), before every step().")
                .def("clear_blades", [](SoftMesh& s) { s.blades.clear(); })
                .def_property_readonly("inside", [](const SoftMesh& s) { return s.inside(); }, "What blades laid bare, a Mesh of its own under this one; None for a body that cannot be cut.")
                .def_property_readonly("blade_count", [](const SoftMesh& s) { return s.blades.size(); })
                .def("volume", [](const SoftMesh& s, int part) {
                         try {
                             return s.volume(part);
                         } catch (const std::out_of_range& e) {
                             throw py::index_error(e.what());
                         }
                     }, py::arg("part") = -1, "m^3 of body at rest, of a part or (-1) of all of them. Pieces that were cut off are parts.")
                .def("add_frame", [](SoftMesh& s, const Matrix4* pose) { return s.addFrame(pose ? *pose : Matrix4()); }, py::arg("pose") = py::none(),
                     "A rigid frame for pins and colliders to be attached to; returns its number.")
                .def("set_frame", [](SoftMesh& s, int frame, const Matrix4& pose) {
                         try {
                             s.setFrame(frame, pose);
                         } catch (const std::out_of_range& e) {
                             throw py::index_error(e.what());
                         }
                     }, py::arg("frame"), py::arg("pose"), "Where the frame is at the end of the next step().")
                .def("pin", [](SoftMesh& s, const std::function<bool(const Vector3&)>& where, const Matrix4* pose) { return s.pin(where, pose ? *pose : Matrix4()); },
                     py::arg("where"), py::arg("pose") = py::none(),
                     "Holds the material where where(point at rest) is true, in a new frame at `pose`; returns the frame.")
                .def("release", &SoftMesh::release, py::arg("frame"), "Lets go of what the frame holds.")
                .def("place", &SoftMesh::place, py::arg("pose"), py::arg("part") = -1, py::arg("velocity") = Vector3(),
                     "Puts the body (one part of it, if given) unstrained at `pose`, moving at `velocity` (m/s).")
                .def("step", &SoftMesh::step, py::arg("dt"),
                     "Asks for dt seconds more (0.1 at most), run when the mesh is next drawn. step(0) says that the frames start from where they are.")
                .def("solve", &SoftMesh::solve, py::call_guard<py::gil_scoped_release>(), "Runs what step() asked for now, on the CPU, and writes the geometry.")
                .def_property_readonly("node_count", &SoftMesh::nodeCount)
                .def_property_readonly("tet_count", &SoftMesh::tetCount)
                .def_property_readonly("part_count", &SoftMesh::partCount)
                .def_property_readonly("center", [](const SoftMesh& s) { return s.center(); })
                .def("center_of", [](const SoftMesh& s, int part) {
                         try {
                             return s.center(part);
                         } catch (const std::out_of_range& e) {
                             throw py::index_error(e.what());
                         }
                     }, py::arg("part"), "A part's centre of mass, as last known.")
                .def("nodes", [](const SoftMesh& s) {
                         const auto& n = s.nodes();
                         py::array_t<float> out({static_cast<py::ssize_t>(n.size()), py::ssize_t(3)});
                         auto a = out.mutable_unchecked<2>();
                         for (py::ssize_t i = 0; i < a.shape(0); ++i) a(i, 0) = n[i].x, a(i, 1) = n[i].y, a(i, 2) = n[i].z;
                         return out;
                     }, "Where the cage's nodes were last known to be, a numpy array of shape (N, 3); drawn by Vulkan, a few frames late.");
        param("youngs_modulus", &SoftMesh::Params::youngsModulus, "Pa: 2e3 a jelly, 2.5e4 a fish, 1e6 soft rubber.");
        param("poisson_ratio", &SoftMesh::Params::poissonRatio, "0.5 would be incompressible.");
        param("density", &SoftMesh::Params::density, "kg/m^3.");
        param("viscosity", &SoftMesh::Params::viscosity, "The material's own relaxation time (s).");
        param("damping", &SoftMesh::Params::damping, "1/s, of the motion about the body's own rigid motion.");
        param("rolling", &SoftMesh::Params::rolling, "1/s, of its turning while it touches something: what is limp does not rock or roll on.");
        param("drag", &SoftMesh::Params::drag, "1/s, toward `wind`.");
        param("iterations", &SoftMesh::Params::iterations, "Elastic sweeps a substep.");
        param("max_substep", &SoftMesh::Params::maxSubstep, "step(dt) is cut into substeps no longer than this (s).");
        param("part_contact", &SoftMesh::Params::partContact, "Whether the parts push on one another, and meet the colliders with their skin; a body of one part has to be made with it.");

        // ---- Hair ------------------------------------------------------------
        auto hair = py::class_<Hair, Mesh, std::shared_ptr<Hair>>(m, "Hair",
                "Real hair (objects/Hair.hpp): a strand of its own for every hair, up to some hundred thousand of them, live. It "
                "follows the bones of a Skeleton, swings behind them, and is drawn as ribbons a hair wide that turn towards the "
                "camera. Moved on the GPU by VulkanRenderer and on the CPU by the others. Call step(dt) every frame before rendering.");
        using HairFloats = py::array_t<float, py::array::c_style | py::array::forcecast>;
        using HairBones = py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast>;
        hair.def(py::init([](const HairFloats& positions, const std::optional<HairFloats>& normals, const std::optional<HairFloats>& colors, const std::optional<HairFloats>& radii,
                             const std::optional<HairBones>& skinIndex, const std::optional<HairFloats>& skinWeight, const py::object& material) {
                     if (positions.ndim() != 3 || positions.shape(2) != 3) throw py::value_error("Hair: positions must have shape (strands, points, 3)");
                     const auto n = positions.shape(0), k = positions.shape(1);
                     const auto take = [&](const auto& given, auto& to, py::ssize_t per, const char* name) {
                         if (!given) return;
                         const bool right = per == 0 ? given->ndim() == 1 && given->shape(0) == n
                                                     : given->ndim() == 3 && given->shape(0) == n && given->shape(1) == k && given->shape(2) == per;
                         if (!right) throw py::value_error(std::string("Hair: ") + name + " must have shape " + (per == 0 ? "(strands,)" : "(strands, points, " + std::to_string(per) + ")"));
                         to.assign(given->data(), given->data() + given->size());
                     };
                     Hair::Strands s;
                     s.points = static_cast<int>(k);
                     s.positions.assign(positions.data(), positions.data() + positions.size());
                     take(normals, s.normals, 3, "normals");
                     take(colors, s.colors, 3, "colors");
                     take(radii, s.radii, 0, "radii");
                     take(skinIndex, s.skinIndex, 4, "skin_index");
                     take(skinWeight, s.skinWeight, 4, "skin_weight");
                     return Hair::create(s, material.is_none() ? nullptr : as_material(material));
                 }),
                 py::arg("positions"), py::arg("normals") = py::none(), py::arg("colors") = py::none(), py::arg("radii") = py::none(),
                 py::arg("skin_index") = py::none(), py::arg("skin_weight") = py::none(), py::arg("material") = py::none(),
                 "positions: (strands, points, 3), m, each strand from its root to its tip, in the skeleton's bind pose. normals: the way out "
                 "of the hair at each point. colors: (strands, points, 3). radii: (strands,), m. skin_index, skin_weight: (strands, points, 4), "
                 "the skeleton's bones. Without a material it gets strand_material().")
                .def_static("strand_material", &Hair::strandMaterial, "Human hair, in the strands' own colours.")
                .def("bind", [](Hair& h, const std::shared_ptr<Skeleton>& skeleton, const std::optional<Matrix4>& bindMatrix) { h.bind(skeleton, bindMatrix.value_or(Matrix4())); },
                     py::arg("skeleton"), py::arg("bind_matrix") = py::none(), "The bones that carry it from now on.")
                .def("step", &Hair::step, py::arg("dt"), "Asks for dt seconds more (0.1 at most), run when it is next drawn.")
                .def("reset", &Hair::reset, "Hangs still where the bones have it when it is next drawn.")
                .def("solve", &Hair::solve, py::arg("camera"), py::arg("pixels"), py::call_guard<py::gil_scoped_release>(),
                     "Runs what was asked for now, on the CPU, for that camera and a picture `pixels` high, and writes the geometry.")
                .def("add_ball", [](Hair& h, const Vector3& center, float radius, int bone) { h.balls.push_back({bone, center, radius}); },
                     py::arg("center"), py::arg("radius"), py::arg("bone") = -1,
                     "A ball the hair stays outside of, in the coordinates of a bone of its skeleton (-1: of the hair itself).")
                .def("clear_balls", [](Hair& h) { h.balls.clear(); })
                .def_property_readonly("ball_count", [](const Hair& h) { return h.balls.size(); })
                .def_property_readonly("strand_count", &Hair::strandCount)
                .def_property_readonly("drawn_count", &Hair::drawnCount, "Of them, in the last picture.")
                .def_property_readonly("point_count", &Hair::pointCount, "On each strand.");
        const auto comb = [&hair](const char* name, float Hair::Params::*field, const char* doc) {
            hair.def_property(name, [field](const Hair& h) { return h.params.*field; }, [field](Hair& h, float v) { h.params.*field = v; }, doc);
        };
        comb("width", &Hair::Params::width, "Times the strands' own.");
        comb("least_pixels", &Hair::Params::leastPixels, "The thinnest a ribbon is drawn: of thinner ones there are fewer.");
        comb("spread", &Hair::Params::spread, "How differently strands that lie together are turned to the light.");
        comb("root_stiffness", &Hair::Params::rootStiffness, "1/s: how fast it comes back, near the root.");
        comb("tip_stiffness", &Hair::Params::tipStiffness, "1/s, at the tip.");
        comb("damping", &Hair::Params::damping, "1/s.");
        comb("reach", &Hair::Params::reach, "m: how far the tip swings from where the bones have it. 0: it does not.");
        comb("press", &Hair::Params::press, "m: how much further in than at rest it may be pressed.");
        comb("breeze", &Hair::Params::breeze, "m/s^2, at the tip.");

        // ---- River -----------------------------------------------------------
        auto river = py::class_<River, Mesh, std::shared_ptr<River>>(m, "River",
                "Running water (objects/River.hpp): a brook, a rapid, a mill pond with its sluice, a fall. The shallow-water "
                "equations on a grid of cells over `bed`, solved on the GPU by both renderers (OpenGL through Vulkan compute) and "
                "on the CPU where there is no Vulkan. Give it a bed, let water in, settle() it, add it to the scene and call "
                "step(dt) every frame before rendering. Its material's flow mode draws ripples and foam that run with the water.");
        py::class_<River::Water>(river, "Water")
                .def_readonly("depth", &River::Water::depth, "m, 0 where it is dry.")
                .def_readonly("level", &River::Water::level, "Height of the surface; of the bed where it is dry; -1e9 past the edges of the site.")
                .def_readonly("velocity", &River::Water::velocity, "m/s.")
                .def_readonly("foam", &River::Water::foam, "0..1.");
        using RiverArea = std::tuple<float, float, float, float>;
        using RiverAreaAnd = std::tuple<float, float, float, float, float>;
        river.def(py::init([](const py::object& bed, float x0, float z0, float width, float length, float cellSize, const py::object& material,
                              const std::vector<py::object>& obstacles, const py::object& ground, const py::object& level, const py::object& reach,
                              float freeboard, const py::object& roughness, const std::vector<RiverAreaAnd>& inflows,
                              const std::vector<std::variant<RiverAreaAnd, RiverArea>>& outflows, const std::vector<std::variant<RiverAreaAnd, RiverArea>>& gates) {
                      River::Site s;
                      s.x0        = x0;
                      s.z0        = z0;
                      s.width     = width;
                      s.length    = length;
                      s.cellSize  = cellSize;
                      s.freeboard = freeboard;
                      s.bed       = river_field(bed, "bed", s);
                      s.ground    = river_field(ground, "ground", s);
                      s.level     = river_field(level, "level", s);
                      s.roughness = river_field(roughness, "roughness", s);
                      if (auto where = river_field(reach, "reach", s, true)) s.reach = [where](float x, float z) { return where(x, z) > 0.5f; };
                      for (const auto& o : obstacles) s.obstacles.push_back(as_object3d(o).get());
                      for (const auto& [ax, az, bx, bz, rate] : inflows) s.inflows.push_back({ax, az, bx, bz, rate});
                      const auto five = [](const std::variant<RiverAreaAnd, RiverArea>& v, float otherwise) {
                          if (const auto* all = std::get_if<RiverAreaAnd>(&v)) return *all;
                          return std::tuple_cat(std::get<RiverArea>(v), std::make_tuple(otherwise));
                      };
                      for (const auto& o : outflows) {
                          const auto [ax, az, bx, bz, at] = five(o, River::Outflow{}.level);
                          s.outflows.push_back({ax, az, bx, bz, at});
                      }
                      for (const auto& g : gates) {
                          const auto [ax, az, bx, bz, opening] = five(g, River::Gate{}.opening);
                          s.gates.push_back({ax, az, bx, bz, opening});
                      }
                      return River::create(s, material.is_none() ? nullptr : as_material(material));
                  }),
                  py::arg("bed"), py::arg("x0"), py::arg("z0"), py::arg("width"), py::arg("length"), py::arg("cell_size") = 0.15f,
                  py::arg("material") = py::none(), py::arg("obstacles") = std::vector<py::object>(), py::arg("ground") = py::none(),
                  py::arg("level") = py::none(), py::arg("reach") = py::none(), py::arg("freeboard") = 0.5f, py::arg("roughness") = py::none(),
                  py::arg("inflows") = std::vector<RiverAreaAnd>(), py::arg("outflows") = std::vector<RiverAreaAnd>(), py::arg("gates") = std::vector<RiverAreaAnd>(),
                  "The site is the rectangle from (x0, z0), width along x and length along z (m). `bed` is the height of what the "
                  "water runs over, `ground` of the ground as drawn where the bed is higher, `level` where the water starts (None: "
                  "dry), `reach` where it may go (None: wherever it could run to, `freeboard` m deep on the way), `roughness` "
                  "Manning's n (None: 0.045). Each is a number, an array of shape (rows along z, columns along x) spread over the "
                  "site, or a function of numpy arrays x, z. `obstacles` stand in the water and raise the bed. inflows are "
                  "(x0, z0, x1, z1, m^3/s), outflows (x0, z0, x1, z1[, level]), gates (x0, z0, x1, z1[, opening in m]).")
                .def_static("stream_material", [](const Color& tint, float clarity) { return River::streamMaterial(tint, clarity); },
                            py::arg("tint") = Color(0.42f, 0.36f, 0.22f), py::arg("clarity") = 1.2f,
                            "Water that is clear to the bottom, `clarity` m of it before the bed is lost to `tint`.")
                .def_readwrite("gravity", &River::gravity)
                .def_readwrite("foam_amount", &River::foamAmount, "How readily the water turns white.")
                .def_readwrite("foam_life", &River::foamLife, "s.")
                .def("step", &River::step, py::arg("dt"), "Asks for dt seconds more (0.1 at most), run when the river is next drawn.")
                .def("settle", &River::settle, py::arg("seconds"), "Asks for `seconds` more, in one go, before the river is next drawn.")
                .def("solve", &River::solve, py::call_guard<py::gil_scoped_release>(),
                     "Runs what was asked for now, on the CPU. Once it has been drawn from the GPU the water is the GPU's, and this does nothing.")
                .def("reset", &River::reset, "The water as it was at the start.")
                .def("set_inflow", &River::setInflow, py::arg("index"), py::arg("rate"), "m^3/s.")
                .def("inflow", &River::inflow, py::arg("index"))
                .def("set_gate", &River::setGate, py::arg("index"), py::arg("opening"), "m.")
                .def("gate", &River::gate, py::arg("index"))
                .def("gate_flow", &River::gateFlow, py::arg("index"), "m^3/s under a gate.")
                .def("at", &River::at, py::arg("x"), py::arg("z"), "The water at a point, as last known (drawn from the GPU, two or three frames late).")
                .def("sample", [](const River& r, const py::array_t<float, py::array::c_style | py::array::forcecast>& points) {
                         if (points.ndim() != 2 || points.shape(1) != 2) throw py::value_error("River.sample: points must have shape (N, 2)");
                         const auto n = points.shape(0);
                         py::array_t<float> out({n, py::ssize_t(6)});
                         const auto p = points.unchecked<2>();
                         auto       a = out.mutable_unchecked<2>();
                         for (py::ssize_t i = 0; i < n; ++i) {
                             const auto w = r.at(p(i, 0), p(i, 1));
                             a(i, 0) = w.depth, a(i, 1) = w.level, a(i, 2) = w.velocity.x, a(i, 3) = w.velocity.y, a(i, 4) = w.velocity.z, a(i, 5) = w.foam;
                         }
                         return out;
                     }, py::arg("points"), "at() for an array of points (x, z): rows of depth, level, velocity x y z, foam.")
                .def_property_readonly("volume", &River::volume, "m^3 in the river.")
                .def_property_readonly("cell_count", &River::cellCount, "Cells the water can reach.")
                .def("landings", [](const River& r) {
                         const auto& l = r.landings();
                         py::array_t<float> out({static_cast<py::ssize_t>(l.size()), py::ssize_t(7)});
                         auto a = out.mutable_unchecked<2>();
                         for (py::ssize_t i = 0; i < a.shape(0); ++i) {
                             a(i, 0) = l[i].position.x, a(i, 1) = l[i].position.y, a(i, 2) = l[i].position.z;
                             a(i, 3) = l[i].velocity.x, a(i, 4) = l[i].velocity.y, a(i, 5) = l[i].velocity.z;
                             a(i, 6) = l[i].flow;
                         }
                         return out;
                     }, "Where water falls to, what throws up spray: rows of position x y z, velocity x y z (m/s), flow (m^2/s, over a metre of its width).");

        // ---- Downwash --------------------------------------------------------
        // The rotor downwash's sources (scenes/Downwash.hpp): jets and ring
        // sources, read by the Vulkan renderer every frame once set as
        // renderer.downwash. A Source handed out by add_jet / add_rings / [i]
        // is a live reference into the list: edit its fields per frame.
        auto downwash = py::class_<Downwash, std::shared_ptr<Downwash>>(m, "Downwash",
                "Rotor downwash and ring sources for the Vulkan renderer (renderer.downwash = dw). A JET is a rotor's "
                "wake: the centre of its rotor plane (world), a thrust (N) and an effective disc radius (m); its "
                "strength follows momentum theory, v_i = sqrt(T / (2 rho A)), relative to the reference rotor (an M350: "
                "90 N through a 1 m disc), and fades with the rotor's height over the struck surface (full under 2 m, "
                "none from 9 m). RINGS leave a point on the water one after another at a speed (a stone, a fish, a "
                "creature surfacing). Up to 8 sources. Readers: a MeshStandardMaterial with ripples > 0 (concentric "
                "rings on its normal, a rougher struck disc), every GrassMesh (blades lean out and are pressed down), "
                "Renderer-owned ParticleField emitters (a hollow blown under the jet). Host-owned particle fields "
                "take the same warp through displace().");
        py::enum_<Downwash::Kind>(downwash, "Kind")
                .value("Jet", Downwash::Kind::Jet)
                .value("Rings", Downwash::Kind::Rings);
        py::class_<Downwash::Source>(downwash, "Source",
                                     "One source; a live reference into its Downwash. Jet fields: center (rotor plane "
                                     "centre), thrust, strength, radius, lobes, lobe_phase, surface_y. Ring fields: "
                                     "center, start_time, speed, spacing, count, amplitude, start_radius, wavelength.")
                .def_readonly("kind", &Downwash::Source::kind)
                .def_readwrite("enabled", &Downwash::Source::enabled)
                .def_readwrite("center", &Downwash::Source::center,
                               "Jet: the centre of the rotor plane, world. Rings: their centre (y unused).")
                .def_readwrite("thrust", &Downwash::Source::thrust, "Jet: N, all the rotors it stands for.")
                .def_readwrite("strength", &Downwash::Source::strength,
                               "Jet: >= 0 sets the share directly (1 = the reference rotor) and thrust is unused; "
                               "negative (default) = from thrust.")
                .def_readwrite("radius", &Downwash::Source::radius, "Jet: effective disc radius, m.")
                .def_readwrite("lobes", &Downwash::Source::lobes, "Jet: the swell's lobes on the water; 0 = round.")
                .def_readwrite("lobe_phase", &Downwash::Source::lobePhase, "Jet: rad.")
                .def_readwrite("surface_y", &Downwash::Source::surfaceY,
                               "Jet: the struck surface's height for the particles (and displace()); NaN (default) "
                               "= each particle's own height. The water and the grass use their own.")
                .def_readwrite("start_time", &Downwash::Source::startTime,
                               "Rings: renderer time (sim_time) the first ring leaves.")
                .def_readwrite("speed", &Downwash::Source::speed, "Rings: m/s outward.")
                .def_readwrite("spacing", &Downwash::Source::spacing, "Rings: m between successive rings.")
                .def_readwrite("count", &Downwash::Source::count, "Rings: how many.")
                .def_readwrite("amplitude", &Downwash::Source::amplitude, "Rings: m, the first ring's height.")
                .def_readwrite("start_radius", &Downwash::Source::startRadius, "Rings: m, where a ring is born.")
                .def_readwrite("wavelength", &Downwash::Source::wavelength, "Rings: m, a ring's crest train.");
        downwash.def(py::init([] { return Downwash::create(); }))
                .def("add_jet", &Downwash::addJet, py::arg("center"), py::arg("thrust") = Downwash::kReferenceThrust,
                     py::arg("radius") = Downwash::kReferenceRadius, py::return_value_policy::reference_internal,
                     "A jet at `center` (the rotor plane's centre); returns its live Source.")
                .def("add_rings", &Downwash::addRings, py::arg("center"), py::arg("start_time"),
                     py::arg("speed") = 0.32f, py::arg("spacing") = 0.29f, py::arg("count") = 6,
                     py::arg("amplitude") = 0.004f, py::return_value_policy::reference_internal,
                     "Rings leaving `center` from `start_time` (renderer time); returns the live Source.")
                .def("__len__", &Downwash::size)
                .def("__getitem__", [](Downwash& d, std::size_t i) -> Downwash::Source& { return d.source(i); },
                     py::arg("index"), py::return_value_policy::reference_internal)
                .def("remove", &Downwash::remove, py::arg("index"),
                     "Removes source `index`; the ones after it move down a place (and so do their references).")
                .def("clear", &Downwash::clear)
                .def_readwrite("ripple_amplitude", &Downwash::rippleAmplitude, "m, the jet's rings at share 1.")
                .def_readwrite("ring_wavelength", &Downwash::ringWavelength, "m, the jet's shortest ring.")
                .def_readwrite("ring_wavelength_growth", &Downwash::ringWavelengthGrowth,
                               "m of ring wavelength per m of radius.")
                .def_readwrite("ring_frequency", &Downwash::ringFrequency,
                               "Wavelengths a second the jet's rings travel outward.")
                .def_readwrite("roughness_boost", &Downwash::roughnessBoost,
                               "Added to the water's roughness in the struck disc.")
                .def_readwrite("lean_max", &Downwash::leanMax, "rad, a blade's lean at the wall jet's peak.")
                .def_readwrite("press_max", &Downwash::pressMax, "Share of a blade's height pressed down under the jet.")
                .def_readwrite("flutter", &Downwash::flutter, "The blades' beat in the jet, a share of the lean.")
                .def_readwrite("hollow_radius", &Downwash::hollowRadius,
                               "m, the hollow the jet blows in a particle cloud at share 1.")
                .def_readwrite("rim_lift", &Downwash::rimLift, "The hollow's rim lifted, a share of its radius.")
                .def_static("induced_velocity", &Downwash::inducedVelocity, py::arg("thrust"), py::arg("radius"),
                            py::arg("air_density") = Downwash::kAirDensity,
                            "Momentum theory's induced velocity sqrt(T / (2 rho pi R^2)), m/s.")
                .def_static("jet_share", &Downwash::jetShare, py::arg("source"),
                            "A jet's share before the height fade (1 = the reference rotor), clamped to [0, 3].")
                .def("warp", &Downwash::warp, py::arg("point"), py::arg("jitter") = 1.f,
                     "The particle hollow on one world point, as the Renderer-owned emitters apply it. `jitter` in "
                     "[0, 1] is the particle's own share of the hollow's radius (0.45 + 0.55 jitter).")
                .def("displace",
                     [](const Downwash& d, py::array_t<float, py::array::c_style> pts) {
                         if (pts.ndim() != 2 || (pts.shape(1) != 3 && pts.shape(1) != 4))
                             throw std::runtime_error("displace: expected an (n, 3) or (n, 4) float32 array");
                         if (!pts.writeable()) throw std::runtime_error("displace: the array is read-only");
                         d.displace(pts.mutable_data(), static_cast<std::size_t>(pts.shape(0)),
                                    static_cast<std::size_t>(pts.shape(1)));
                     },
                     py::arg("points").noconvert(),
                     "The particle hollow over host-owned positions, in place: an (n, 3) or (n, 4) C-contiguous "
                     "float32 array of WORLD points (a HostRing field's buffer before submit). The renderer warps "
                     "only the particles its own emitters integrate; this is the same warp for the rest. Each "
                     "row's share of the hollow is a hash of its index: keep a particle in its row.");

        // ---- Points ----------------------------------------------------------
        auto points = py::class_<Points, Object3D, std::shared_ptr<Points>>(m, "Points");
        bind_object3d_api(points);
        points.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& matObj) {
                    if (!g) g = BufferGeometry::create();
                    auto mat = as_material(matObj);
                    if (!mat) mat = PointsMaterial::create();
                    return Points::create(std::move(g), std::move(mat));
                }),
                   py::arg("geometry") = std::shared_ptr<BufferGeometry>{}, py::arg("material") = py::none())
                .def_property_readonly("geometry", &Points::geometry)
                .def_property_readonly("material", [](Points& p) { return PyMaterial(material_to_py(p.material())); });

        // ---- Line / LineSegments ---------------------------------------------
        auto line = py::class_<Line, Object3D, std::shared_ptr<Line>>(m, "Line");
        bind_object3d_api(line);
        line.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                    return Line::create(std::move(g), as_material(mat));
                }),
                 py::arg("geometry") = std::shared_ptr<BufferGeometry>{}, py::arg("material") = py::none())
                .def_property_readonly("geometry", &Line::geometry)
                .def_property_readonly("material", [](Line& l) { return PyMaterial(material_to_py(l.material())); })
                .def("compute_line_distances", &Line::computeLineDistances);

        // LineSegments inherits Line's concrete Object3D API (non-virtual base).
        auto lineSeg = py::class_<LineSegments, Line, std::shared_ptr<LineSegments>>(m, "LineSegments");
        lineSeg.def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                    return LineSegments::create(std::move(g), as_material(mat));
                }),
                    py::arg("geometry") = std::shared_ptr<BufferGeometry>{}, py::arg("material") = py::none());

        // ---- Sprite ----------------------------------------------------------
        py::class_<Sprite, Object3D, std::shared_ptr<Sprite>>(m, "Sprite")
                .def(py::init([](std::shared_ptr<SpriteMaterial> mat) {
                    return Sprite::create(std::move(mat));
                }),
                     py::arg("material") = std::shared_ptr<SpriteMaterial>{})
                .def_readwrite("center", &Sprite::center)
                .def_readwrite("screen_space", &Sprite::screenSpace,
                               "Draw over the scene, in pixels: position is the offset from screen_anchor, y up, and "
                               "scale the size. render_order decides what is on top. A parent's transform is not applied.")
                .def_readwrite("screen_anchor", &Sprite::screenAnchor,
                               "The place in the window that position counts from: (0, 0) the bottom-left corner, (1, 1) "
                               "the top-right, (0, 1), the default, the top-left.")
                .def_property_readonly("material", [](Sprite& s) { return PyMaterial(material_to_py(s.material())); });

        // ---- Background / Fog ------------------------------------------------
        py::class_<Background>(m, "Background")
                .def(py::init<int>(), py::arg("color"))
                .def(py::init<const Color&>(), py::arg("color"))
                .def(py::init<const std::shared_ptr<Texture>&>(), py::arg("texture"))
                .def("is_color", &Background::isColor)
                .def("is_texture", &Background::isTexture);
        py::implicitly_convertible<int, Background>();
        py::implicitly_convertible<Color, Background>();

        py::class_<Fog>(m, "Fog")
                .def(py::init<const Color&, float, float>(), py::arg("color"), py::arg("near") = 1.f, py::arg("far") = 1000.f)
                .def_readwrite("color", &Fog::color)
                .def_readwrite("near", &Fog::nearPlane)
                .def_readwrite("far", &Fog::farPlane);

        py::class_<FogExp2>(m, "FogExp2")
                .def(py::init<const Color&, float>(), py::arg("color"), py::arg("density") = 0.00025f,
                     "Exponential (Beer-Lambert) participating-media fog. density = σ_t (extinction per metre). "
                     "On Vulkan with full volumetric single scattering, on GL evenly lit.")
                .def_readwrite("color",   &FogExp2::color)
                .def_readwrite("density", &FogExp2::density);

        // ---- HeightFog (scene.height_fog) ------------------------------------
        py::class_<HeightFog>(m, "HeightFog",
                              "Fog in a layer over the ground, on both renderers: assign to scene.height_fog. The extinction "
                              "is density * exp(-max(y - base_y, 0) / falloff) per metre at world height y. scene.set_fog "
                              "and scene.set_fog_exp2 give the colour (white without one), and stay as even air under the "
                              "layer; with a density of 0 here, theirs is what lies in the layer.")
                .def(py::init([](float density, float baseY, float falloff, float noiseAmount, float topNoise, float topNoiseScale, float topNoiseSpeed) {
                         return HeightFog{density, baseY, falloff, noiseAmount, topNoise, topNoiseScale, topNoiseSpeed};
                     }),
                     py::arg("density") = 0.02f, py::arg("base_y") = 0.f, py::arg("falloff") = 80.f, py::arg("noise_amount") = 0.6f,
                     py::arg("top_noise") = 0.f, py::arg("top_noise_scale") = 150.f, py::arg("top_noise_speed") = 4.f)
                .def_readwrite("density", &HeightFog::density, "Extinction per metre at and below base_y.")
                .def_readwrite("base_y", &HeightFog::baseY)
                .def_readwrite("falloff", &HeightFog::falloff, "The layer thins to 1/e over this height above base_y (m).")
                .def_readwrite("noise_amount", &HeightFog::noiseAmount,
                               "VulkanRenderer only: how much a drifting noise breaks up the glow of lamps in the layer, 0 to 1.")
                .def_readwrite("top_noise", &HeightFog::topNoise,
                               "Above 0 the top of the layer climbs and falls by up to this many metres, after a drifting 3D "
                               "noise. The sky, particles and splats see the layer level.")
                .def_readwrite("top_noise_scale", &HeightFog::topNoiseScale, "The size of the noise's largest features (m).")
                .def_readwrite("top_noise_speed", &HeightFog::topNoiseSpeed, "How fast the noise changes in place (m/s).")
                .def("__eq__", [](const HeightFog& a, const HeightFog& b) { return a == b; }, py::is_operator());

        // ---- SceneWind (scene.wind) ------------------------------------------
        const auto vector2Of = [](const py::object& v) {
            if (py::isinstance<Vector2>(v)) return v.cast<Vector2>();
            const auto s = v.cast<std::array<float, 2>>();
            return Vector2(s[0], s[1]);
        };
        py::class_<SceneWind>(m, "SceneWind",
                              "The wind that swaying instanced meshes lean with (InstancedMesh.sway): gusts "
                              "travelling downwind, a breath and a wandering direction. `time` is the caller's "
                              "clock in seconds: held, the plants stand still.")
                .def(py::init([vector2Of](const py::object& toward, float strength, float time) {
                         SceneWind w;
                         if (!toward.is_none()) w.toward = vector2Of(toward);
                         w.strength = strength;
                         w.time     = time;
                         return w;
                     }),
                     py::arg("toward") = py::none(), py::arg("strength") = 0.f, py::arg("time") = 0.f)
                .def_property("toward", [](SceneWind& w) -> Vector2& { return w.toward; },
                              [vector2Of](SceneWind& w, const py::object& v) { w.toward = vector2Of(v); },
                              py::return_value_policy::reference_internal,
                              "The way the air moves, in world x and z.")
                .def_readwrite("strength", &SceneWind::strength, "1: lean and flutter as set on each mesh; 0: calm.")
                .def_readwrite("time", &SceneWind::time, "The wind's clock, s.");

        // ---- Scene -----------------------------------------------------------
        py::class_<Scene, Object3D, std::shared_ptr<Scene>>(m, "Scene")
                .def(py::init(&Scene::create))
                .def_readwrite("wind", &Scene::wind, "The scene's SceneWind (InstancedMesh.sway).")
                .def_property("background",
                              [](Scene& s) { return s.background; },
                              [](Scene& s, const py::object& v) {
                                  if (v.is_none()) {
                                      s.background = Background();
                                  } else if (py::isinstance<Texture>(v)) {
                                      s.background = Background(v.cast<std::shared_ptr<Texture>>());
                                  } else {
                                      s.background = v.cast<Background>();// int / Color / Background
                                  }
                              },
                              "What is behind the scene: a Color or a hex int, or a Texture (an equirect HDR from "
                              "RGBELoader, say). Assign None for nothing.")
                // The image-based-lighting environment map (an equirect HDR Texture
                // from RGBELoader). Drives IBL on standard/physical materials; the GL
                // renderer PMREM-prefilters it. None to clear.
                .def_readwrite("environment", &Scene::environment)
                .def_property("override_material",
                              [](const Scene& s) { return PyMaterial(material_to_py(s.overrideMaterial)); },
                              [](Scene& s, const py::object& mat) { s.overrideMaterial = as_material(mat); })
                .def_readwrite("auto_update", &Scene::autoUpdate)
                // three.js background/environment knobs (GL only; Vulkan ignores
                // them). The rotations are Euler values mutable in place, like
                // Object3D.rotation: scene.environment_rotation.y = 0.5 works.
                .def_readwrite("background_blurriness", &Scene::backgroundBlurriness,
                               "Blur of a texture background, 0 (sharp) .. 1 (fully diffuse).")
                .def_readwrite("background_intensity", &Scene::backgroundIntensity,
                               "Linear multiplier on a texture background (not a Color one).")
                .def_readwrite("background_rotation", &Scene::backgroundRotation)
                .def_readwrite("environment_intensity", &Scene::environmentIntensity,
                               "Multiplier on the image-based light of every material lit by `environment`.")
                .def_readwrite("environment_rotation", &Scene::environmentRotation)
                // Convenience: linear distance fog. (scene.fog is a std::variant
                // under the hood; this avoids exposing the variant to Python.)
                .def("set_fog", [](Scene& s, const Color& c, float near, float far) { s.fog = Fog(c, near, far); },
                     py::arg("color"), py::arg("near") = 1.f, py::arg("far") = 1000.f)
                .def("set_fog_exp2", [](Scene& s, const Color& c, float density) { s.fog = FogExp2(c, density); },
                     py::arg("color"), py::arg("density") = 0.02f,
                     "Exponential participating-media fog. On Vulkan: Beer-Lambert + volumetric scattering. "
                     "Call renderer.fog_anisotropy to tune the Henyey-Greenstein phase (0 = isotropic, "
                     "+0.9 = forward god-rays, -0.9 = back-scatter halo).")
                .def("clear_fog", [](Scene& s) { s.fog.reset(); })
                .def_property("height_fog",
                              [](Scene& s) -> HeightFog* { return s.heightFog ? &*s.heightFog : nullptr; },
                              [](Scene& s, const std::optional<HeightFog>& fog) { s.heightFog = fog; },
                              py::return_value_policy::reference_internal,
                              "The scene's HeightFog, which lays its fog in a layer over the ground, or None (the "
                              "default). Its fields can be set in place: scene.height_fog.density = 0.01.");
    }

}// namespace threepp_py
