// Materials. The Material base exposes the shared render-state fields; each
// concrete material adds its own scalar/color knobs. Texture-map slots
// (shared_ptr<Texture>) are intentionally omitted until the texture/loader
// layer is bound — every field here is a value type or enum.
#include "bindings.hpp"

#include "threepp/constants.hpp"
#include "threepp/materials/MeshDepthMaterial.hpp"// not aggregated by materials.hpp
#include "threepp/materials/materials.hpp"

using namespace threepp;

namespace threepp_py {

    py::object material_to_py(const std::shared_ptr<Material>& mat) {
        if (!mat) return py::none();
#define THREEPP_TRY_MAT(T)                              \
    if (auto p = std::dynamic_pointer_cast<T>(mat)) {   \
        return py::cast(p);                             \
    }
        THREEPP_TRY_MAT(MeshPhysicalMaterial)// before Standard — Physical IS-A Standard
        THREEPP_TRY_MAT(MeshStandardMaterial)
        THREEPP_TRY_MAT(MeshPhongMaterial)
        THREEPP_TRY_MAT(MeshBasicMaterial)
        THREEPP_TRY_MAT(MeshLambertMaterial)
        THREEPP_TRY_MAT(MeshNormalMaterial)
        THREEPP_TRY_MAT(MeshDepthMaterial)
        THREEPP_TRY_MAT(PointsMaterial)
        THREEPP_TRY_MAT(LineBasicMaterial)
        THREEPP_TRY_MAT(SpriteMaterial)
        THREEPP_TRY_MAT(ShadowMaterial)
#undef THREEPP_TRY_MAT
        return py::cast(mat);
    }

    std::shared_ptr<Material> as_material(const py::handle& h) {
        if (h.is_none()) return nullptr;
#define THREEPP_CAST_MAT(T)        \
    if (py::isinstance<T>(h)) {     \
        return h.cast<std::shared_ptr<T>>(); \
    }
        THREEPP_CAST_MAT(MeshPhysicalMaterial)// before Standard — Physical IS-A Standard
        THREEPP_CAST_MAT(MeshStandardMaterial)
        THREEPP_CAST_MAT(MeshPhongMaterial)
        THREEPP_CAST_MAT(MeshBasicMaterial)
        THREEPP_CAST_MAT(MeshLambertMaterial)
        THREEPP_CAST_MAT(MeshNormalMaterial)
        THREEPP_CAST_MAT(MeshDepthMaterial)
        THREEPP_CAST_MAT(PointsMaterial)
        THREEPP_CAST_MAT(LineBasicMaterial)
        THREEPP_CAST_MAT(SpriteMaterial)
        THREEPP_CAST_MAT(ShadowMaterial)
#undef THREEPP_CAST_MAT
        if (!py::isinstance<Material>(h)) throw py::type_error("expected a Material, got " + type_name(h));
        return h.cast<std::shared_ptr<Material>>();
    }

    // Concrete materials derive from Material *virtually*, so the same pybind11
    // virtual-base hazard as Object3D applies: accessing inherited base fields
    // through the Material base corrupts memory. Bind the shared base fields on
    // each concrete material via concrete member pointers (&T::field).
    template<class Cls>
    static void bind_material_base_fields(Cls& c) {
        using T = typename Cls::type;
        c.def_readwrite("name", &T::name)
                .def_readwrite("opacity", &T::opacity)
                .def_readwrite("transparent", &T::transparent)
                .def_readwrite("side", &T::side)
                .def_readwrite("vertex_colors", &T::vertexColors)
                .def_readwrite("depth_test", &T::depthTest)
                .def_readwrite("depth_write", &T::depthWrite)
                .def_readwrite("visible", &T::visible)
                .def_readwrite("fog", &T::fog)
                .def_readwrite("blending", &T::blending)
                .def_readwrite("alpha_test", &T::alphaTest)
                .def_readwrite("tone_mapped", &T::toneMapped)
                .def_readwrite("polygon_offset", &T::polygonOffset)
                .def_readwrite("polygon_offset_factor", &T::polygonOffsetFactor)
                .def_readwrite("polygon_offset_units", &T::polygonOffsetUnits)
                .def_readwrite("premultiplied_alpha", &T::premultipliedAlpha)
                // Sort-free stochastic transparency (three.js alphaHash): opacity
                // becomes coverage against a stable hash. Pair with MSAA/TAA.
                .def_readwrite("alpha_hash", &T::alphaHash)
                // A transparent double-sided material draws back faces, then front
                // faces; True restores the single pass (three.js forceSinglePass).
                .def_readwrite("force_single_pass", &T::forceSinglePass)
                // The stencil test and its writes (three.js stencil*), for clipping one
                // draw by an earlier one. stencil_write also switches the TEST on, so a
                // material that only tests sets it too, with its ops left at Keep. GL only.
                .def_readwrite("color_write", &T::colorWrite)
                .def_readwrite("stencil_write", &T::stencilWrite)
                .def_readwrite("stencil_ref", &T::stencilRef)
                .def_readwrite("stencil_func", &T::stencilFunc)
                .def_readwrite("stencil_func_mask", &T::stencilFuncMask)
                .def_readwrite("stencil_write_mask", &T::stencilWriteMask)
                .def_readwrite("stencil_fail", &T::stencilFail)
                .def_readwrite("stencil_z_fail", &T::stencilZFail)
                .def_readwrite("stencil_z_pass", &T::stencilZPass)
                // Bump the material version so backends that cache derived
                // per-material GPU state (Vulkan MaterialDesc SSBO) re-upload
                // after a runtime property edit. No-op visual cost on GL.
                .def("needs_update", [](T& mat) { mat.needsUpdate(); })
                .def("dispose", [](T& mat) { mat.dispose(); })
                .def("__repr__", [](const T& mat) { return "<threepp." + mat.type() + ">"; });
    }

    // Set the properties `keywords` names on `self`, for a material's constructor.
    // Through the bound property, so a keyword converts exactly as an assignment
    // does, and a property bound tomorrow is a keyword with no second list to keep.
    static void set_properties(const py::object& self, const py::kwargs& keywords) {
        const py::handle cls = py::type::handle_of(self);
        for (const auto& [key, value] : keywords) {
            const auto name = py::cast<std::string>(key);
            // Looked up on the class: a method (dispose) is an attribute but no property.
            const py::object property = py::getattr(cls, key, py::none());
            if (!PyObject_TypeCheck(property.ptr(), &PyProperty_Type)) {
                throw py::type_error(type_name(self) + "() got an unexpected keyword argument '" + name + "'");
            }
            if (PyObject_SetAttr(self.ptr(), key.ptr(), value.ptr()) != 0) {
                // The setter's own error lists the types it takes but not which keyword it is about.
                // Fetched before type_name looks anything up: a lookup may drop an error that is still
                // pending (CPython 3.12 does), and raise_from crashes without one.
                py::error_already_set cause;
                py::raise_from(cause, PyExc_TypeError,
                               (type_name(self) + "(): bad value for '" + name + "', got " + type_name(value)).c_str());
                throw py::error_already_set();
            }
        }
    }

    // The constructor of a concrete material: every property is a keyword.
    template<class Cls>
    static void bind_material_init(Cls& c) {
        using T = typename Cls::type;
        c.def(py::init([](const py::kwargs& keywords) {
                  auto mat = T::create();
                  if (!keywords.empty()) set_properties(py::cast(mat), keywords);
                  return mat;
              }),
              "The keyword arguments set the properties of the same name: "
              "MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; "
              "a name that is no property raises TypeError.");
    }

    void init_materials(py::module_& m) {

        // ---- Enums -----------------------------------------------------------
        py::enum_<Side>(m, "Side")
                .value("Front", Side::Front)
                .value("Back", Side::Back)
                .value("Double", Side::Double);

        py::enum_<Blending>(m, "Blending")
                // "NoBlending" (the three.js name), not "None": a Python keyword
                // cannot be spelled as an attribute, so `tp.Blending.None` would
                // be a SyntaxError and unrepresentable in the type stubs.
                .value("NoBlending", Blending::None)
                .value("Normal", Blending::Normal)
                .value("Additive", Blending::Additive)
                .value("Subtractive", Blending::Subtractive)
                .value("Multiply", Blending::Multiply)
                .value("Custom", Blending::Custom);

        py::enum_<CombineOperation>(m, "CombineOperation")
                .value("Multiply", CombineOperation::Multiply)
                .value("Mix", CombineOperation::Mix)
                .value("Add", CombineOperation::Add);

        py::enum_<DepthPacking>(m, "DepthPacking")
                .value("Basic", DepthPacking::Basic)
                .value("RGBA", DepthPacking::RGBA);

        py::enum_<StencilFunc>(m, "StencilFunc")
                .value("Never", StencilFunc::Never)
                .value("Less", StencilFunc::Less)
                .value("Equal", StencilFunc::Equal)
                .value("LessEqual", StencilFunc::LessEqual)
                .value("Greater", StencilFunc::Greater)
                .value("NotEqual", StencilFunc::NotEqual)
                .value("GreaterEqual", StencilFunc::GreaterEqual)
                .value("Always", StencilFunc::Always);

        py::enum_<StencilOp>(m, "StencilOp")
                .value("Zero", StencilOp::Zero)
                .value("Keep", StencilOp::Keep)
                .value("Replace", StencilOp::Replace)
                .value("Increment", StencilOp::Increment)
                .value("Decrement", StencilOp::Decrement)
                .value("IncrementWrap", StencilOp::IncrementWrap)
                .value("DecrementWrap", StencilOp::DecrementWrap)
                .value("Invert", StencilOp::Invert);

        // ---- Material base ---------------------------------------------------
        // Abstract; never instantiated. Registered so concrete materials can
        // declare it as a pybind base (for isinstance and the as_material /
        // material_to_py shared_ptr<Material> bridge) — and carrying the shared
        // fields, so `Mesh.material` can be typed `Material | None` rather than a
        // union of every concrete class. A type checker then offers exactly the
        // fields EVERY material has, and `isinstance` narrows to the rest.
        //
        // These handlers take `py::object` and reach the fields through
        // as_material(), so the Derived -> Material step is a C++ shared_ptr
        // conversion, which resolves the VIRTUAL base correctly. Never
        // `[](Material& self)`: that asks pybind11 for the adjustment, which is
        // the corruption the note above bind_material_base_fields warns about.
        //
        // Runtime cost is nil: every concrete material binds these directly, and
        // those shadow these in the Python MRO. This is the base's *declaration*.
        auto material = py::class_<Material, std::shared_ptr<Material>>(m, "Material");
#define THREEPP_MAT_FIELD(pyname, field)                                                        \
    material.def_property(                                                                      \
            pyname,                                                                             \
            [](const py::object& self) { return as_material(self)->field; },                    \
            [](const py::object& self, decltype(Material::field) v) { as_material(self)->field = v; })
        THREEPP_MAT_FIELD("name", name);
        THREEPP_MAT_FIELD("opacity", opacity);
        THREEPP_MAT_FIELD("transparent", transparent);
        THREEPP_MAT_FIELD("side", side);
        THREEPP_MAT_FIELD("vertex_colors", vertexColors);
        THREEPP_MAT_FIELD("depth_test", depthTest);
        THREEPP_MAT_FIELD("depth_write", depthWrite);
        THREEPP_MAT_FIELD("visible", visible);
        THREEPP_MAT_FIELD("fog", fog);
        THREEPP_MAT_FIELD("blending", blending);
        THREEPP_MAT_FIELD("alpha_test", alphaTest);
        THREEPP_MAT_FIELD("tone_mapped", toneMapped);
        THREEPP_MAT_FIELD("polygon_offset", polygonOffset);
        THREEPP_MAT_FIELD("polygon_offset_factor", polygonOffsetFactor);
        THREEPP_MAT_FIELD("polygon_offset_units", polygonOffsetUnits);
        THREEPP_MAT_FIELD("premultiplied_alpha", premultipliedAlpha);
        THREEPP_MAT_FIELD("alpha_hash", alphaHash);
        THREEPP_MAT_FIELD("force_single_pass", forceSinglePass);
#undef THREEPP_MAT_FIELD
        material.def("needs_update", [](const py::object& self) { as_material(self)->needsUpdate(); })
                .def("dispose", [](const py::object& self) { as_material(self)->dispose(); })
                .def("__repr__", [](const py::object& self) { return "<threepp." + as_material(self)->type() + ">"; });

        // ---- MeshBasicMaterial ----------------------------------------------
        auto basic = py::class_<MeshBasicMaterial, Material, std::shared_ptr<MeshBasicMaterial>>(m, "MeshBasicMaterial");
        bind_material_base_fields(basic);
        bind_material_init(basic);
        basic.def_readwrite("color", &MeshBasicMaterial::color)
                .def_readwrite("wireframe", &MeshBasicMaterial::wireframe)
                .def_readwrite("wireframe_linewidth", &MeshBasicMaterial::wireframeLinewidth)
                .def_readwrite("reflectivity", &MeshBasicMaterial::reflectivity)
                .def_readwrite("refraction_ratio", &MeshBasicMaterial::refractionRatio)
                .def_readwrite("combine", &MeshBasicMaterial::combine)
                .def_readwrite("map", &MeshBasicMaterial::map)
                .def_readwrite("alpha_map", &MeshBasicMaterial::alphaMap)
                .def_readwrite("ao_map", &MeshBasicMaterial::aoMap)
                .def_readwrite("specular_map", &MeshBasicMaterial::specularMap)
                .def_readwrite("env_map", &MeshBasicMaterial::envMap);

        // ---- MeshStandardMaterial -------------------------------------------
        auto standard = py::class_<MeshStandardMaterial, Material, std::shared_ptr<MeshStandardMaterial>>(m, "MeshStandardMaterial");
        bind_material_base_fields(standard);
        bind_material_init(standard);
        standard.def_readwrite("color", &MeshStandardMaterial::color)
                .def_readwrite("roughness", &MeshStandardMaterial::roughness)
                .def_readwrite("metalness", &MeshStandardMaterial::metalness)
                .def_readwrite("emissive", &MeshStandardMaterial::emissive)
                .def_readwrite("emissive_intensity", &MeshStandardMaterial::emissiveIntensity)
                .def_readwrite("translucency", &MeshStandardMaterial::translucency)
                .def_readwrite("translucency_color", &MeshStandardMaterial::translucencyColor)
                .def_readwrite("hair", &MeshStandardMaterial::hair,
                               "0..1: shade the mesh as hair cards (Vulkan deferred): a sheen along the "
                               "strand (the card's v), light through the hair, softer self-shadow. 0 = off.")
                .def_readwrite("skin", &MeshStandardMaterial::skin,
                               "0..1: shade the surface as skin (Vulkan deferred): light spreads a few mm under "
                               "it, red furthest (a softer, red edge between light and shadow, pores fade from "
                               "the diffuse light), and thin parts glow when lit from behind. 0 = off.")
                .def_readwrite("skin_scatter", &MeshStandardMaterial::skinScatter,
                               "How far light spreads under a skin surface, as a multiple of human skin's "
                               "(scene units in metres). 1 = human skin.")
                .def_readwrite("flat_shading", &MeshStandardMaterial::flatShading)
                .def_readwrite("wireframe", &MeshStandardMaterial::wireframe)
                .def_readwrite("wireframe_linewidth", &MeshStandardMaterial::wireframeLinewidth)
                .def_readwrite("normal_scale", &MeshStandardMaterial::normalScale)
                .def_readwrite("env_map_intensity", &MeshStandardMaterial::envMapIntensity)
                .def_readwrite("ripples", &MeshStandardMaterial::ripples,
                               "Flat water under a rotor downwash (renderer.downwash): > 0 gives the G-buffer normal "
                               "the downwash's concentric rings and its struck disc's roughness, scaled by this value "
                               "(1 = as tuned). 0 (default) = off. Vulkan deferred G-buffer only. Changed on a material "
                               "already rendered, call needs_update() as for any material value.")
                .def_readwrite("flow", &MeshStandardMaterial::flow,
                               "Running water whose mesh carries its own flow (Vulkan deferred G-buffer only): > 0 "
                               "turns the flow mode on. The geometry's 'uv2' holds the water's velocity (m/s along "
                               "world x, z), its 'uv' x the foam (0..1). The normal map, laid over world XZ at "
                               "flow_tile metres a tile, is carried along the velocity in two crossfaded phases of "
                               "flow_period s; flow scales its tilt (which grows with the speed too). Foam, broken up "
                               "by the normal map's alpha, whitens the surface toward flow_foam_albedo and takes "
                               "flow_foam of a transmissive material's transmission. Set flow_time (s) every frame "
                               "with needs_update(). 0 (default) = off.")
                .def_readwrite("flow_tile", &MeshStandardMaterial::flowTile,
                               "Metres of water surface per tile of the normal map in flow mode (default 0.5).")
                .def_readwrite("flow_period", &MeshStandardMaterial::flowPeriod,
                               "Seconds of each of the flow mode's two crossfaded phases (default 1).")
                .def_readwrite("flow_time", &MeshStandardMaterial::flowTime,
                               "The flow mode's clock in seconds: set it every frame (with needs_update()).")
                .def_readwrite("flow_foam", &MeshStandardMaterial::flowFoam,
                               "Share of a transmissive material's transmission the flow mode's foam takes (default 1: "
                               "full foam is opaque).")
                .def_readwrite("flow_foam_albedo", &MeshStandardMaterial::flowFoamAlbedo,
                               "The flow mode's foam albedo (linear grey, default 0.8).")
                .def_readwrite("map", &MeshStandardMaterial::map)
                .def_readwrite("normal_map", &MeshStandardMaterial::normalMap)
                .def_readwrite("roughness_map", &MeshStandardMaterial::roughnessMap)
                .def_readwrite("metalness_map", &MeshStandardMaterial::metalnessMap)
                .def_readwrite("emissive_map", &MeshStandardMaterial::emissiveMap)
                .def_readwrite("ao_map", &MeshStandardMaterial::aoMap)
                .def_readwrite("ao_map_intensity", &MeshStandardMaterial::aoMapIntensity)
                .def_readwrite("alpha_map", &MeshStandardMaterial::alphaMap)
                .def_readwrite("bump_map", &MeshStandardMaterial::bumpMap)
                .def_readwrite("displacement_map", &MeshStandardMaterial::displacementMap,
                               "Moves the mesh's vertices along their normals (three.js displacementMap): a vertex moves "
                               "by map.r * displacement_scale + displacement_bias, in scene units. The mesh needs normals "
                               "and uv; a 8-bit map steps in 1/255 of the scale, so give a float texture "
                               "(float_texture) for fine relief. The Vulkan renderer displaces the real geometry (rays, "
                               "shadows and the path tracer see it) and shades it with normals recomputed from the "
                               "displaced triangles; see VulkanRenderer.set_displacement_detail for a coarse mesh.")
                .def_readwrite("displacement_scale", &MeshStandardMaterial::displacementScale,
                               "Scale of displacement_map, in scene units per unit of the map's red channel (default 1).")
                .def_readwrite("displacement_bias", &MeshStandardMaterial::displacementBias,
                               "Offset added to the displacement, in scene units (default 0).")
                .def_readwrite("env_map", &MeshStandardMaterial::envMap)
                // The world-anchored detail layer (MaterialWithDetailMap): a
                // per-PIXEL triplanar, stochastically tiled albedo and
                // normal/roughness tap that needs no UVs -- the only way to put
                // grain on a marching-cubes soup finer than its triangles.
                // Vulkan deferred G-buffer only; GL ignores it.
                .def_readwrite("detail_map", &MeshStandardMaterial::detailMap,
                               "LINEAR albedo modulation texture, 0.5 = neutral.")
                .def_readwrite("detail_repeat", &MeshStandardMaterial::detailRepeat,
                               "Detail repeats per world metre (albedo AND normal layers).")
                .def_readwrite("detail_strength", &MeshStandardMaterial::detailStrength,
                               "0..1 strength of the detail albedo modulation.")
                .def_readwrite("detail_normal_map", &MeshStandardMaterial::detailNormalMap,
                               "LINEAR RGBA: RGB tangent-space normal (0.5 = flat), A = roughness "
                               "modulation (0.5 = neutral). Inert when None.")
                .def_readwrite("detail_normal_scale", &MeshStandardMaterial::detailNormalScale,
                               "Tangent-space xy perturbation scale of the detail normal.")
                .def_readwrite("detail_rough_strength", &MeshStandardMaterial::detailRoughStrength,
                               "0..1 strength of the detail roughness modulation.")
                // Terrain splat bands (MaterialWithTerrainMaps): `map` stays the
                // coarse macro colour; a weight map in the mesh's UVs picks up to
                // four repeating, world-anchored band sets that resolve the
                // surface at screen density (stochastic tiling, triplanar on steep
                // faces, height-blended borders). Until now only TerrainTiles
                // could set these; a terrain loaded from a file could not.
                // Vulkan deferred G-buffer only; GL ignores it.
                .def_readwrite("terrain_weight_map", &MeshStandardMaterial::terrainWeightMap,
                               "LINEAR RGBA in the mesh's UVs: the coverage of bands 0..3. A sum under 1 "
                               "leaves the rest to the macro `map` (roads: all zero). None switches the bands off.")
                .def_readwrite("terrain_normal_map", &MeshStandardMaterial::terrainNormalMap,
                               "LINEAR RGB in the mesh's UVs: the world-space surface normal (n * 0.5 + 0.5), "
                               "in place of the interpolated vertex normal. Optional.")
                .def(
                        "set_terrain_band",
                        [](MeshStandardMaterial& m, int band, std::shared_ptr<Texture> albedo,
                           std::shared_ptr<Texture> normalRough, float repeat, float roughness) {
                            if (band < 0 || band >= MeshStandardMaterial::kTerrainBands)
                                throw py::index_error("set_terrain_band: band must be 0..3");
                            const auto b = static_cast<size_t>(band);
                            m.terrainBandAlbedo[b] = std::move(albedo);
                            m.terrainBandNormalRough[b] = std::move(normalRough);
                            m.terrainBandRepeat[b] = repeat;
                            m.terrainBandRoughness[b] = roughness;
                        },
                        py::arg("band"), py::arg("albedo"), py::arg("normal_rough") = nullptr,
                        py::arg("repeat") = 0.5f, py::arg("roughness") = 0.9f,
                        "One band's repeating set. albedo: LINEAR RGBA, RGB a 0.5-neutral overlay of the macro "
                        "colour, A the material's height (0.5 = neutral) for the height blend. normal_rough: LINEAR "
                        "RGBA, RGB a tangent-space normal (0.5 = flat), A a roughness modulation (0.5 = neutral). "
                        "repeat: repeats per world metre. roughness: the band's base roughness, which replaces the "
                        "material's where the band covers.")
                .def_readwrite("terrain_band_strength", &MeshStandardMaterial::terrainBandStrength,
                               "0..1 strength of the bands' albedo overlay.")
                .def_readwrite("terrain_band_normal_scale", &MeshStandardMaterial::terrainBandNormalScale,
                               "Tangent-space xy perturbation scale of the bands' normals.")
                .def_readwrite("terrain_band_rough_strength", &MeshStandardMaterial::terrainBandRoughStrength,
                               "0..1 strength of the bands' roughness modulation.")
                .def_readwrite("terrain_height_blend", &MeshStandardMaterial::terrainHeightBlend,
                               "How sharply coverage turns to the band standing tallest (0 = a plain cross-fade).")
                // The ground's far tint: what the ground carries where its plants
                // are no longer drawn (a carpet of grass or heath that ends at a
                // streaming radius hands over to ground of its own colour).
                .def(
                        "set_terrain_band_far_tint",
                        [](MeshStandardMaterial& m, int band, float r, float g, float b) {
                            if (band < 0 || band >= MeshStandardMaterial::kTerrainBands)
                                throw py::index_error("set_terrain_band_far_tint: band must be 0..3");
                            m.terrainBandFarTint[static_cast<size_t>(band)] = Color(r, g, b);
                        },
                        py::arg("band"), py::arg("r"), py::arg("g"), py::arg("b"),
                        "The linear rgb multiply band 0..3's share of the ground's albedo takes far from the eye: the "
                        "colour that band's vegetation gives the ground from a distance, over the ground's own. "
                        "(1, 1, 1) leaves the band as it is. Read with terrain_far_start and terrain_far_end.")
                .def(
                        "terrain_band_far_tint",
                        [](const MeshStandardMaterial& m, int band) {
                            if (band < 0 || band >= MeshStandardMaterial::kTerrainBands)
                                throw py::index_error("terrain_band_far_tint: band must be 0..3");
                            const Color& c = m.terrainBandFarTint[static_cast<size_t>(band)];
                            return py::make_tuple(c.r, c.g, c.b);
                        },
                        py::arg("band"), "Band 0..3's far tint as (r, g, b).")
                .def_readwrite("terrain_far_start", &MeshStandardMaterial::terrainFarStart,
                               "Metres from the camera where the bands' far tints begin.")
                .def_readwrite("terrain_far_end", &MeshStandardMaterial::terrainFarEnd,
                               "Metres from the camera where the far tints are in full. At or under terrain_far_start "
                               "(the default, 0 and 0) there is no far tint.");

        // ---- MeshPhysicalMaterial -------------------------------------------
        // Extends Standard with the transmissive / clearcoat / attenuation set —
        // the water material (Ocean), glass, etc. Standard's fields come through
        // the pybind base; only the physical-layer scalars are added here.
        // (ior is a property: the C++ setter keeps reflectivity in sync.)
        auto physical = py::class_<MeshPhysicalMaterial, MeshStandardMaterial,
                                   std::shared_ptr<MeshPhysicalMaterial>>(m, "MeshPhysicalMaterial");
        bind_material_init(physical);
        physical.def_property("ior",
                              [](const MeshPhysicalMaterial& self) { return self.ior; },
                              &MeshPhysicalMaterial::setIor)
                .def_readwrite("transmission", &MeshPhysicalMaterial::transmission,
                               "0 = opaque, 1 = fully transmissive (water/glass).")
                .def_readwrite("thickness", &MeshPhysicalMaterial::thickness,
                               "Thickness of the volume under a transmissive surface (three.js / glTF). "
                               "0 (default) = thin-walled: a sheet such as a window, seen straight through. "
                               "> 0 = the mesh bounds a volume (a glass ball, a bottle): refracted in and out; "
                               "GL offsets and absorbs over this distance, the ray tracers use the mesh. On an "
                               "Ocean it is the water body's proxy depth (attenuation_color^(2*thickness/"
                               "attenuation_distance)).")
                .def_readwrite("attenuation_color", &MeshPhysicalMaterial::attenuationColor,
                               "Beer-Lambert tint per attenuation_distance of travel — the water colour lever.")
                .def_readwrite("attenuation_distance", &MeshPhysicalMaterial::attenuationDistance,
                               "Distance (m) over which attenuation_color is applied once; smaller = murkier.")
                .def_readwrite("scatter_color", &MeshPhysicalMaterial::scatterColor,
                               "Single-scattering albedo weight per channel — what the medium puts BACK into "
                               "the ray. Inert unless scatter_distance > 0.")
                .def_readwrite("scatter_distance", &MeshPhysicalMaterial::scatterDistance,
                               "Scattering mean free path (m), i.e. 1/sigma_s. 0 (default) = no in-scatter and "
                               "the pure-absorption water body, bit-identical to before this field existed. "
                               "Read by the Vulkan deferred water body only.")
                .def_readwrite("clearcoat", &MeshPhysicalMaterial::clearcoat)
                .def_readwrite("clearcoat_roughness", &MeshPhysicalMaterial::clearcoatRoughness)
                // KHR_materials_specular. Unlike clearcoat (which the Vulkan
                // deferred evaluates only for transmission materials), these
                // scale/tint dielectric F0 in the OPAQUE shading path on BOTH
                // backends — the knob for "less specular without more
                // roughness" (porous surfaces: soil, plaster, unfinished wood).
                .def_readwrite("specular_intensity", &MeshPhysicalMaterial::specularIntensity,
                               "Scales dielectric F0 linearly; 0 kills the specular lobe "
                               "(direct and environment) entirely. Default 1.")
                .def_readwrite("specular_color", &MeshPhysicalMaterial::specularColor,
                               "Tints dielectric F0; applied together with specular_intensity.")
                .def_readwrite("dispersion", &MeshPhysicalMaterial::dispersion)
                .def_readwrite("iridescence", &MeshPhysicalMaterial::iridescence)
                .def_readwrite("iridescence_ior", &MeshPhysicalMaterial::iridescenceIOR)
                .def_readwrite("iridescence_thickness_nm", &MeshPhysicalMaterial::iridescenceThicknessNm)
                // KHR_materials_sheen. The C++ material has no separate `sheen`
                // scalar: sheen_color (default black) is the amount.
                .def_readwrite("sheen_color", &MeshPhysicalMaterial::sheenColor,
                               "Sheen tint (KHR_materials_sheen), default black.")
                .def_readwrite("sheen_roughness", &MeshPhysicalMaterial::sheenRoughness,
                               "Sheen roughness in [0, 1] (default 0).")
                // A planar mirror of the near scene as the specular environment
                // (GLRenderer): what tp.PlanarReflection renders. Where the
                // mirror holds a drawn pixel it replaces the env map's
                // reflection; where it holds nothing the env map stays. None
                // (the default) leaves the shader exactly as it was.
                .def_readwrite("planar_reflection", &MeshPhysicalMaterial::planarReflection,
                               "The mirror texture (tp.PlanarReflection.texture), or None. GLRenderer only.")
                .def_readwrite("planar_reflection_matrix", &MeshPhysicalMaterial::planarReflectionMatrix,
                               "World position -> the mirror's texture coordinates "
                               "(tp.PlanarReflection.texture_matrix, or set both with its apply()).")
                .def_readwrite("planar_reflection_distortion", &MeshPhysicalMaterial::planarReflectionDistortion,
                               "Metres the lookup moves per unit tilt of the shading normal off the surface: "
                               "how much the normal map breaks the mirror up. Default 2.");

        // ---- MeshPhongMaterial ----------------------------------------------
        auto phong = py::class_<MeshPhongMaterial, Material, std::shared_ptr<MeshPhongMaterial>>(m, "MeshPhongMaterial");
        bind_material_base_fields(phong);
        bind_material_init(phong);
        phong.def_readwrite("color", &MeshPhongMaterial::color)
                .def_readwrite("specular", &MeshPhongMaterial::specular)
                .def_readwrite("shininess", &MeshPhongMaterial::shininess)
                .def_readwrite("emissive", &MeshPhongMaterial::emissive)
                .def_readwrite("emissive_intensity", &MeshPhongMaterial::emissiveIntensity)
                .def_readwrite("flat_shading", &MeshPhongMaterial::flatShading)
                .def_readwrite("wireframe", &MeshPhongMaterial::wireframe)
                .def_readwrite("reflectivity", &MeshPhongMaterial::reflectivity)
                .def_readwrite("combine", &MeshPhongMaterial::combine)
                .def_readwrite("map", &MeshPhongMaterial::map)
                .def_readwrite("normal_map", &MeshPhongMaterial::normalMap)
                .def_readwrite("specular_map", &MeshPhongMaterial::specularMap)
                .def_readwrite("emissive_map", &MeshPhongMaterial::emissiveMap)
                .def_readwrite("ao_map", &MeshPhongMaterial::aoMap)
                .def_readwrite("alpha_map", &MeshPhongMaterial::alphaMap)
                .def_readwrite("bump_map", &MeshPhongMaterial::bumpMap)
                .def_readwrite("env_map", &MeshPhongMaterial::envMap);

        // ---- MeshLambertMaterial --------------------------------------------
        auto lambert = py::class_<MeshLambertMaterial, Material, std::shared_ptr<MeshLambertMaterial>>(m, "MeshLambertMaterial");
        bind_material_base_fields(lambert);
        bind_material_init(lambert);
        lambert.def_readwrite("color", &MeshLambertMaterial::color)
                .def_readwrite("emissive", &MeshLambertMaterial::emissive)
                .def_readwrite("emissive_intensity", &MeshLambertMaterial::emissiveIntensity)
                .def_readwrite("wireframe", &MeshLambertMaterial::wireframe)
                .def_readwrite("reflectivity", &MeshLambertMaterial::reflectivity)
                .def_readwrite("map", &MeshLambertMaterial::map)
                .def_readwrite("emissive_map", &MeshLambertMaterial::emissiveMap)
                .def_readwrite("ao_map", &MeshLambertMaterial::aoMap)
                .def_readwrite("alpha_map", &MeshLambertMaterial::alphaMap)
                .def_readwrite("env_map", &MeshLambertMaterial::envMap);

        // ---- MeshNormalMaterial ---------------------------------------------
        auto normal = py::class_<MeshNormalMaterial, Material, std::shared_ptr<MeshNormalMaterial>>(m, "MeshNormalMaterial");
        bind_material_base_fields(normal);
        bind_material_init(normal);
        normal.def_readwrite("flat_shading", &MeshNormalMaterial::flatShading)
                .def_readwrite("wireframe", &MeshNormalMaterial::wireframe)
                .def_readwrite("normal_scale", &MeshNormalMaterial::normalScale)
                .def_readwrite("normal_map", &MeshNormalMaterial::normalMap)
                .def_readwrite("bump_map", &MeshNormalMaterial::bumpMap)
                .def_readwrite("displacement_scale", &MeshNormalMaterial::displacementScale)
                .def_readwrite("displacement_bias", &MeshNormalMaterial::displacementBias)
                .def_readwrite("displacement_map", &MeshNormalMaterial::displacementMap);

        // ---- MeshDepthMaterial ----------------------------------------------
        // Renders fragment depth (optionally RGBA-packed). Assign via
        // scene.override_material to produce a depth pass on the GL path.
        auto depth = py::class_<MeshDepthMaterial, Material, std::shared_ptr<MeshDepthMaterial>>(m, "MeshDepthMaterial");
        bind_material_base_fields(depth);
        bind_material_init(depth);
        depth.def_readwrite("depth_packing", &MeshDepthMaterial::depthPacking)
                .def_readwrite("wireframe", &MeshDepthMaterial::wireframe)
                .def_readwrite("wireframe_linewidth", &MeshDepthMaterial::wireframeLinewidth)
                .def_readwrite("displacement_scale", &MeshDepthMaterial::displacementScale)
                .def_readwrite("displacement_bias", &MeshDepthMaterial::displacementBias)
                .def_readwrite("map", &MeshDepthMaterial::map)
                .def_readwrite("alpha_map", &MeshDepthMaterial::alphaMap)
                .def_readwrite("displacement_map", &MeshDepthMaterial::displacementMap);

        // ---- PointsMaterial --------------------------------------------------
        auto pointsMat = py::class_<PointsMaterial, Material, std::shared_ptr<PointsMaterial>>(m, "PointsMaterial");
        bind_material_base_fields(pointsMat);
        bind_material_init(pointsMat);
        pointsMat.def_readwrite("color", &PointsMaterial::color)
                .def_readwrite("size", &PointsMaterial::size)
                .def_readwrite("size_attenuation", &PointsMaterial::sizeAttenuation)
                .def_readwrite("map", &PointsMaterial::map)
                .def_readwrite("alpha_map", &PointsMaterial::alphaMap);

        // ---- LineBasicMaterial ----------------------------------------------
        auto lineMat = py::class_<LineBasicMaterial, Material, std::shared_ptr<LineBasicMaterial>>(m, "LineBasicMaterial");
        bind_material_base_fields(lineMat);
        bind_material_init(lineMat);
        lineMat.def_readwrite("color", &LineBasicMaterial::color)
                .def_readwrite("linewidth", &LineBasicMaterial::linewidth);

        // ---- SpriteMaterial --------------------------------------------------
        auto spriteMat = py::class_<SpriteMaterial, Material, std::shared_ptr<SpriteMaterial>>(m, "SpriteMaterial");
        bind_material_base_fields(spriteMat);
        bind_material_init(spriteMat);
        spriteMat.def_readwrite("color", &SpriteMaterial::color)
                .def_readwrite("rotation", &SpriteMaterial::rotation)
                .def_readwrite("size", &SpriteMaterial::size)
                .def_readwrite("size_attenuation", &SpriteMaterial::sizeAttenuation)
                .def_readwrite("map", &SpriteMaterial::map)
                .def_readwrite("alpha_map", &SpriteMaterial::alphaMap);

        // ---- ShadowMaterial --------------------------------------------------
        auto shadow = py::class_<ShadowMaterial, Material, std::shared_ptr<ShadowMaterial>>(m, "ShadowMaterial");
        bind_material_base_fields(shadow);
        bind_material_init(shadow);
        shadow.def_readwrite("color", &ShadowMaterial::color);
    }

}// namespace threepp_py
