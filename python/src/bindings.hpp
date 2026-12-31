// Shared declarations for the threepp pybind11 module. The module is split
// across several translation units; each registers a slice of the API through
// one of the init_* helpers below, all called from PYBIND11_MODULE in
// bindings.cpp.
#ifndef THREEPP_PY_BINDINGS_HPP
#define THREEPP_PY_BINDINGS_HPP

#include <pybind11/pybind11.h>

#include "scene_caster.hpp"// Object3D and its subclasses: constant-time loads

#include <memory>
#include <string>

namespace threepp {
    class Material;
    class Object3D;
    class Renderer;
}

namespace threepp_py {

    namespace py = pybind11;

    // ── GIL policy ─────────────────────────────────────────────────────────
    // Any def whose C++ body stalls the caller — PhysX step, a GPU frame, a
    // device-idle readback, a sensor scan — releases the GIL for the stall so
    // other Python threads (torch inference, dataset writers, ROS spinners)
    // keep running. Rules, in order of how expensive they are to violate:
    //  1. Never touch a py::* object (numpy arrays included) while released —
    //     build numpy AFTER the release scope closes.
    //  2. Callbacks that C++ may invoke while released must re-acquire:
    //     manual py::function wraps take py::gil_scoped_acquire (see
    //     bind_physx on_pre_substep); std::function params via
    //     pybind11/functional.h re-acquire automatically.
    //  3. gil_scoped_release does not nest. Release at the LEAF call only
    //     (see PyVulkanRenderer's *_released helpers), never in a wrapper
    //     around something that releases internally.
    //  4. Never hold a C++ mutex across a release if any other def takes that
    //     mutex with the GIL held — that is a lock-order deadlock (see the
    //     scan_begin/scan_collect restructure in bind_render.cpp).
    // Plain member-function defs with no py::* in the body can use
    // py::call_guard<py::gil_scoped_release>() instead (PhysxWorld.step).

    // Returns `mat` wrapped as its concrete Python material type (so e.g.
    // mesh.material.roughness works), downcasting in C++ to dodge pybind11's
    // virtual-base limitation. Defined in bind_materials.cpp.
    py::object material_to_py(const std::shared_ptr<threepp::Material>& mat);

    // Convert a Python material (or None) to shared_ptr<Material> safely:
    // pybind11 corrupts the pointer when up-casting across the `virtual Material`
    // base, so cast to the concrete type and let C++ up-cast. Defined in
    // bind_materials.cpp; used by every object constructor that takes a material.
    std::shared_ptr<threepp::Material> as_material(const py::handle& h);

    // Same idea for objects: convert a Python Object3D-derived value to
    // shared_ptr<Object3D> across threepp's `virtual Object3D` base without
    // tripping pybind11's broken pointer adjustment. None raises TypeError, so
    // a caller may dereference the result. Defined in bind_core.cpp.
    std::shared_ptr<threepp::Object3D> as_object3d(const py::handle& h);

    // as_object3d for a caller that gives None a meaning: None is an empty pointer.
    std::shared_ptr<threepp::Object3D> as_object3d_or_null(const py::handle& h);

    // A py::object the type stubs name `T`, for a def that builds its return
    // value by hand and should still read like one that returned a T*
    // (pybind11 names a bare py::object `object`). Never an argument type.
    template<class T>
    class NamedObject : public py::object {
        static int anyObject(PyObject*) { return 1; }

    public:
        PYBIND11_OBJECT_DEFAULT(NamedObject, py::object, anyObject)
    };

    // A node of the scene graph handed back by a lookup on `self`
    // (get_object_by_name, a light's get_target), or None. These used to carry
    // py::keep_alive<0, 1>, so the node kept `self` alive through pybind11's
    // patient table, which the garbage collector cannot see: a lookup that
    // returned `self` made it immortal, and a clone's root and its nodes,
    // fetched from each other, kept each other alive in a cycle (the dune
    // buggy leaked every opponent's car). Not needed for a shared-owned node,
    // which is everything add() put in a tree and every object Python made:
    // pybind11 adopts its control block (Object3D derives
    // enable_shared_from_this), so the proxy owns it. Only a node nothing
    // shares, a light's built-in default target, still ties its proxy to
    // `self`, which owns it. Defined in bind_core.cpp.
    NamedObject<threepp::Object3D> node_to_py(threepp::Object3D* node, threepp::Object3D& self);

    // The name of a Python object's class, for an error that says what came instead.
    inline std::string type_name(const py::handle& h) {
        return py::str(py::type::handle_of(h).attr("__name__"));
    }

    // Docstring of Object3D.add, bound at both Object3D binding sites.
    inline constexpr const char* kAddDoc =
            "Add each object as a child. The scene keeps the C++ object, not the Python one: keep a reference of "
            "your own to an instance of a class you derived, or children, parent and a raycast give it back as the "
            "threepp class, without your attributes and methods.";

    // Docstring of Object3D.resident, bound at both Object3D binding sites
    // (bind_core.cpp, and bind_objects.cpp for the virtual-base leaves).
    inline constexpr const char* kResidentDoc =
            "Vulkan renderer hint for a mesh that waits hidden to be shown (a brake light, a muzzle flash): "
            "it gets its renderer entries (geometry upload, BLAS, TLAS instance), hidden, from the first "
            "render that sees it, so its first show (visible or material.visible True) costs what any later "
            "toggle costs instead of a structural scene rebuild. A mesh that has been drawn keeps its "
            "entries while hidden anyway; this is for one hidden before it was ever drawn. The price is "
            "paid up front, so set it only on meshes that will be shown. Set on a hidden mesh after it was "
            "rendered, the next render builds its entries; clearing it keeps the entries a mesh has. False "
            "by default; checked on the mesh itself, not inherited; no effect on overlays, particle "
            "billboards, ParticleFields or LOD levels.";

    // Docstrings of Object3D.ray_shadow_distance / ray_shadow_from /
    // ray_shadow_stand_in / ray_cast_shadow, bound at the same two sites.
    inline constexpr const char* kRayShadowDistanceDoc =
            "Vulkan ray-traced shadow level of detail: each instance whose bounds lie wholly farther than this "
            "many metres from the eye is left out of the shadow and GI rays (sun, soft sun, translucency, fog "
            "shafts, GI and probe rays; reflections still see it), so a dense far forest stops costing every "
            "shadow ray its triangles. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by "
            "default.";
    inline constexpr const char* kRayShadowFromDoc =
            "The reverse of ray_shadow_distance, for a far shadow proxy such as impostor cards: an instance "
            "whose bounds reach nearer than this many metres casts no ray-traced shadow, and one wholly beyond "
            "it casts even while its LOD fade (InstancedMesh.set_fades) hides it from the raster. Set it to the "
            "detailed mesh's ray_shadow_distance so each tree casts from exactly one of the two. Read off the "
            "mesh, else its nearest ancestor that sets one. 0 (off) by default.";
    inline constexpr const char* kRayShadowStandInDoc =
            "For the last level of detail that is a model, where a flat picture (a transparent material, which "
            "casts no shadow) is drawn in its place farther off. True: an instance that its LOD fade "
            "(Mesh.set_fade, InstancedMesh.set_fades) takes out goes on casting its Vulkan ray-traced shadow, so "
            "the light on the ground stays as it was where the levels change hands. The picture is not darkened "
            "by the model it stands for, and no reflection shows the model. Fade 0 is out; fade 0 with the "
            "complement set has yet to come in and casts nothing. Read off the mesh, else its nearest ancestor "
            "that sets one. False by default.";
    inline constexpr const char* kRayCastShadowDoc =
            "Vulkan ray-traced shadow override: True casts (also for geometry under a Camera, which casts no "
            "ray shadow by default), False never casts (still seen by reflections), None keeps the default. "
            "Read off the mesh, else its nearest ancestor that sets one. None by default.";

    // The string userData entry for `key` as a Python str, or None when the key
    // is absent or the value is not a string. Read access for scripts to the
    // editor's flat `key=value;...` configs (spline, physics, script), which
    // are all stored as strings. Defined in bind_core.cpp; bound on Object3D
    // there and re-bound concretely on the virtual-base leaves in
    // bind_objects.cpp.
    py::object user_data_string(const threepp::Object3D& o, const std::string& key);

    // The write side of the same escape hatch, and the reason it exists: a
    // GENERATOR script builds real scene content, and content that cannot carry
    // `userData["physics"]` is content the play session will never simulate.
    // Strings only, for the reason the reader gives — and an empty value ERASES
    // the entry, which is how every editor config spells "off". Defined in
    // bind_core.cpp and re-bound concretely in bind_objects.cpp, exactly like
    // the reader.
    void set_user_data_string(threepp::Object3D& o, const std::string& key, const std::string& value);

    void init_log(py::module_& m);// LogLevel, set_log_level(s), capture_log, take_log
    void init_math(py::module_& m);
    void init_textures(py::module_& m);
    void init_core(py::module_& m);
    void init_geometries(py::module_& m);
    // BVH + Ray queries (mesh-vs-mesh overlap / distance); needs BufferGeometry
    // from init_geometries and Ray/Box3/Matrix4 from init_math.
    void init_bvh(py::module_& m);
    void init_curves(py::module_& m);// Curve2/Curve3, CatmullRomCurve3, LineCurve(3), SplineCurve, Path, Shape
    void init_editor(py::module_& m);// threepp.editor — SplinePath sampling of authored splines
    // threepp.editor, physics half — RigidBody/SoftBody handles onto the live
    // play session. Defined only where the PhysX SDK was found, and must be
    // called AFTER init_editor, which creates the submodule it adds to.
    void init_editor_physics(py::module_& m);
    // threepp.editor, sensor half — read handles onto the proprioceptive sensors
    // the play session is running. Same gating and ordering as the physics half.
    void init_editor_sensors(py::module_& m);
    // threepp.editor, camera half — the read handle onto the play session's
    // colour cameras. Editor-only like the two above (it needs a play session),
    // and likewise must follow init_editor, but NOT gated on PhysX: an image is
    // a renderer product, so a build without the SDK still has this one.
    void init_editor_camera(py::module_& m);
    // threepp.editor.sound_from_object. Must follow init_editor. The name is there
    // without THREEPP_WITH_AUDIO too, and answers None.
    void init_editor_sound(py::module_& m);
    // threepp.editor, authoring half — add() for a generator script to build
    // document content. Editor-only for the same reason as the physics half (the
    // wheel has no document), and likewise must follow init_editor.
    void init_editor_authoring(py::module_& m);
    void init_materials(py::module_& m);
    void init_objects(py::module_& m);
    void init_ocean(py::module_& m);// DisplacedMesh + Ocean; no-op unless built with Vulkan
    void init_animation(py::module_& m);
    void init_cameras(py::module_& m);
    void init_lights(py::module_& m);
    void init_helpers(py::module_& m); // AxesHelper, GridHelper, ArrowHelper, box/camera/skeleton/light helpers
    void init_audio(py::module_& m);     // AudioListener, Audio, PositionalAudio; no-op unless THREEPP_WITH_AUDIO
    void init_pointcloud(py::module_& m); // VoxelGrid, ICP, MarchingCubes
    void init_sdf(py::module_& m);        // threepp.sdf: solids as distance functions, and their triangles
    void init_bake(py::module_& m);       // Bake: textures for a mesh out of a more detailed shape
    void init_skin(py::module_& m);       // skin_weights: which bones each vertex follows
    void init_terrain(py::module_& m);   // TerrainGenerator + TerrainParams
    void init_vegetation(py::module_& m); // TreeGenerator, TreeTextures
    void init_fauna(py::module_& m);      // Flock (extras/fauna ambient birds)
    void init_vehicle(py::module_& m);    // Buggy, BuggyDrive, BuggyDust
    void init_character(py::module_& m);  // HumanoidModel, HumanoidAnimator, HumanoidGesture, CharacterController
    void init_industrial(py::module_& m); // PalletRack, pallets and their goods
    void init_cloth(py::module_& m);      // Cloth + ClothMesh (extras/cloth; needs BufferGeometry, Vector3)
    // ParticleField (weather / granular fields; Vulkan-only at render time).
    // Needs Mesh from init_objects, Material from init_materials, BufferGeometry
    // from init_geometries and Texture from init_textures.
    void init_particles(py::module_& m);
    void init_splats(py::module_& m);    // SplatLoader + SplatCloud (3D Gaussian Splatting; GL + Vulkan)
    void init_render(py::module_& m);
    void init_loaders(py::module_& m);
    void init_robot(py::module_& m); // URDFLoader + Robot (articulated Object3D)
    void init_text(py::module_& m);  // fonts, Text2D/Text3D, TextSprite, SVGLoader
    void init_vulkan(py::module_& m);// no-op unless built with the Vulkan backend
    void init_ui(py::module_& m);    // threepp.ui: the native user interface; after init_render and init_vulkan
    void init_plot(py::module_& m);  // threepp.plot: figures; after init_ui
    void init_imgui(py::module_& m); // no-op unless built with imgui
    // RoomEnvironment, PMREMGenerator and the EffectComposer passes (GL only);
    // after init_render (GLRenderer) and init_math (Box3).
    void init_postprocessing(py::module_& m);
    void init_physx(py::module_& m); // no-op unless built with the omniverse-physx-sdk
    void init_vehicle_physics(py::module_& m);// BuggyPhysics, after init_vehicle and init_physx; no-op without PhysX
    void init_sensor_base(py::module_& m);// Sensor + NoiseModel + RangeNoiseModel; always available
    void init_sensors(py::module_& m);// proprioceptive sensors (Imu); no-op without PhysX

    // If `h` is the Python VulkanRenderer facade, returns the underlying
    // threepp::Renderer* (for ImGui's Vulkan overlay), else nullptr. Defined in
    // bind_vulkan.cpp; returns nullptr in a GL-only build.
    threepp::Renderer* py_vulkan_native_renderer(const py::handle& h);

}// namespace threepp_py

namespace pybind11::detail {

    template<class T>
    struct handle_type_name<threepp_py::NamedObject<T>> {
        static constexpr auto name = make_caster<T>::name;
    };

}// namespace pybind11::detail

#endif// THREEPP_PY_BINDINGS_HPP
