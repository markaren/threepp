// ParticleField: weather and granular fields whose particle count the CPU never
// walks, exposed to Python.
//
// The GL backend draws the billboards of an Ownership.Renderer field and the
// density of an Ownership.HostRing one (see the header, ON GL); any other field is
// a valid Mesh that draws nothing there. The class is built into the library unconditionally, so
// tp.ParticleField exists on a GL-only build too.
//
// Bound as a subclass of the already-registered Mesh (Mesh is a non-virtual
// base of ParticleField, so the concrete Object3D API bound on Mesh comes
// through safely) — the same pattern as InstancedMesh, DisplacedMesh and Flock.
// Materials still arrive through as_material(): pybind11 corrupts a pointer
// up-cast across threepp's `virtual Material` base.
//
// The API divides in half by Ownership, and calling the wrong half THROWS in
// C++ (std::runtime_error -> RuntimeError in Python) rather than silently
// rendering an empty field:
//
//   Ownership.Renderer  set_emitter / set_emitter_time / set_follow_center
//   Ownership.HostRing  submit / set_live_count
//   Ownership.Interop   set_live_count (positions come from a foreign device API)
//
// Weather (rain, snow, embers, dust) is Ownership.Renderer: a closed-form
// device emitter, reproducible, seekable, and free on the bus.
#include "bindings.hpp"
#include "list_copies.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#ifdef THREEPP_PY_HAS_VULKAN
#include "threepp/objects/DisplacedMesh.hpp"// Spray::ocean
#endif
#include "threepp/textures/Texture.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace threepp;

namespace threepp_py {

    void init_particles(py::module_& m) {

        auto cls = py::class_<ParticleField, Mesh, std::shared_ptr<ParticleField>>(m, "ParticleField");

        // ── enums ───────────────────────────────────────────────────────────
        py::enum_<ParticleField::Ownership>(cls, "Ownership")
                .value("Interop", ParticleField::Ownership::Interop,
                       "A foreign device API (CUDA/PhysX) writes the positions. NOT reproducible.")
                .value("HostRing", ParticleField::Ownership::HostRing,
                       "The CPU owns the positions; feed them with submit().")
                .value("Renderer", ParticleField::Ownership::Renderer,
                       "The GPU owns the positions, written from the closed-form EmitterParams. "
                       "This is what weather uses.");

        py::enum_<ParticleField::WSemantic>(cls, "WSemantic")
                .value("InvMass", ParticleField::WSemantic::InvMass,
                       "w is PhysX's inverse mass; the radius comes from Config.uniform_radius.")
                .value("Radius", ParticleField::WSemantic::Radius,
                       "w IS the world radius (so emitter size_jitter is free per-particle variety).");

        // ── Config ──────────────────────────────────────────────────────────
        py::class_<ParticleField::Config>(cls, "Config")
                .def(py::init<>())
                .def_readwrite("capacity", &ParticleField::Config::capacity,
                               "Fixed for life — a field is created ONCE at its final capacity and "
                               "never resized (creating/destroying one is a structural scene change: "
                               "entry re-expansion, device idle, TAA history clear). Park a field with "
                               "set_live_count(0) instead.")
                .def_readwrite("ownership", &ParticleField::Config::ownership, "Who writes the positions.")
                .def_readwrite("w_semantic", &ParticleField::Config::wSemantic, "What the w channel means.")
                .def_readwrite("uniform_radius", &ParticleField::Config::uniformRadius,
                               "World radius the MeshRepr proxy geometry is authored at; also the "
                               "billboard/density size reference.")
                .def_readwrite("orientations", &ParticleField::Config::orientations,
                               "Allocate the snorm16x4 per-particle orientation buffer.")
                .def_readwrite("attributes", &ParticleField::Config::attributes,
                               "Allocate the per-particle vec4 appearance buffer (rgb = linear HDR "
                               "radiance, a reserved). It rides the POSITIONS' path exactly: under "
                               "Ownership.Interop it is a second exported allocation handed back by "
                               "the same enable_particle_field_interop call and snapshotted by the "
                               "same per-frame copy, so positions and colours can never diverge. "
                               "With it on, BillboardRepr uses attribute.rgb INSTEAD of the "
                               "color_hot/color_cool ramp — one scheme or the other, never a blend.")
                .def_readwrite("host_stable_slots", &ParticleField::Config::hostStableSlots,
                               "HostRing only: the host promises index i is the SAME particle in "
                               "every submit (fixed pool, dead slots left at w < 0, no compaction). "
                               "That makes the previous ring slot a real prevPositions buffer, which "
                               "is what BillboardRepr.stretch_seconds — the velocity streak — needs; "
                               "without the promise the stretch stays off on a host field. A frame "
                               "the host skips falls back to round sprites rather than smearing over "
                               "two steps, and a freshly spawned slot streaks from its predecessor "
                               "for one frame (bounded by stretch_max; spend it under a fade-in).");

        // ── MeshRepr (lit proxy per particle) ───────────────────────────────
        // geometry/material are set through set_mesh_repr, which also keeps the
        // field's own Mesh material in step — mutate the rest here.
        py::class_<ParticleField::MeshRepr>(cls, "MeshRepr")
                .def_readwrite("lod_far", &ParticleField::MeshRepr::lodFar,
                               "Metres beyond which the proxy collapses to zero area and the billboard "
                               "is expected to take over (BillboardRepr.lod_near). 0 = no LOD.")
                .def_readwrite("lod_fade", &ParticleField::MeshRepr::lodFade,
                               "Metres of soft shrink below lod_far, so the swap cross-dissolves.")
                .def_readwrite("near_cull", &ParticleField::MeshRepr::nearCull,
                               "Shrink particles closer than this to the camera; caps how big the "
                               "nearest one may get. 0 = off.")
                .def_readwrite("enabled", &ParticleField::MeshRepr::enabled);

        // ── BillboardRepr (additive, unlit, post-upscaler) ──────────────────
        py::class_<ParticleField::BillboardRepr>(cls, "BillboardRepr")
                .def_readwrite("texture", &ParticleField::BillboardRepr::texture,
                               "Optional sprite that MODULATES the procedural quad (rgb tint x alpha). "
                               "None binds a 1x1 white default.")
                .def_readwrite("size_scale", &ParticleField::BillboardRepr::sizeScale,
                               "Multiplies the particle radius.")
                .def_readwrite("color_hot", &ParticleField::BillboardRepr::colorHot,
                               "Linear HDR radiance at age 0.")
                .def_readwrite("color_cool", &ParticleField::BillboardRepr::colorCool,
                               "Linear HDR radiance at end of life.")
                .def_readwrite("intensity", &ParticleField::BillboardRepr::intensity,
                               "HDR scale on both colours. Additive over a field the camera stands "
                               "INSIDE — rain wants ~0.07, not ~0.5.")
                .def_readwrite("softness", &ParticleField::BillboardRepr::softness,
                               "0 = a tight spark, 1 = a broad glow.")
                .def_readwrite("core_weight", &ParticleField::BillboardRepr::coreWeight,
                               "Weight of the fixed 1-2 px core dot under the softness-shaped "
                               "skirt. 0.85 (the default) is the pre-knob look; big soft smoke "
                               "parcels set ~0 so a dense field stops speckling.")
                .def_readwrite("fade_power", &ParticleField::BillboardRepr::fadePower,
                               "Brightness over life: (1 - age_frac)^fade_power. 0 = no fade (rain).")
                .def_readwrite("bright_jitter", &ParticleField::BillboardRepr::brightJitter,
                               "Per-particle brightness spread, hashed.")
                .def_readwrite("size_taper", &ParticleField::BillboardRepr::sizeTaper,
                               "Radius over life: r *= (1 - size_taper * age_frac). Default 0.55. The Vulkan "
                               "renderer clamps it to [0, 1]: 0 keeps the size, 1 shrinks the sprite to "
                               "nothing at the end of its life. A negative value acts as 0; it does not "
                               "make the puff grow.")
                .def_readwrite("stretch_seconds", &ParticleField::BillboardRepr::stretchSeconds,
                               "Seconds of travel to smear the quad over, along the particle's own "
                               "analytic velocity. 0 = a round sprite; rain without this reads as HAIL.")
                .def_readwrite("stretch_max", &ParticleField::BillboardRepr::stretchMax,
                               "Streak cap in multiples of the radius (WORLD units).")
                .def_readwrite("stretch_max_screen", &ParticleField::BillboardRepr::stretchMaxScreen,
                               "Streak cap as a fraction of the frame HEIGHT (NDC). 0 = off; ~0.045 "
                               "stops the nearest drop painting a bar across the frame.")
                .def_readwrite("near_fade", &ParticleField::BillboardRepr::nearFade,
                               "Fade the sprite out below this camera distance (m). 0 = off.")
                .def_readwrite("soft_distance", &ParticleField::BillboardRepr::softDistance,
                               "Soft particles: fade the sprite toward the scene behind it over this "
                               "many metres of view depth, so a quad through the ground meets it as a "
                               "gradient instead of a hard line. 0 = off (the default). Vulkan only.")
                .def_readwrite("fog", &ParticleField::BillboardRepr::fog,
                               "Share of the camera leg's fog (scene.fog, scene.height_fog, the underwater murk) "
                               "that dims the sprites: exp(-fog x optical depth). 1 (default) = physical; 0 = "
                               "unfogged, as material.fog = False; in between for sky-scale sprites km away, whose "
                               "sky is fogged by a horizon band, not by its distance.")
                .def_readwrite("lod_near", &ParticleField::BillboardRepr::lodNear,
                               "Quads CLOSER than this collapse — MeshRepr.lod_far is the complementary "
                               "gate on the same field. 0 = off.")
                .def_readwrite("lod_fade", &ParticleField::BillboardRepr::lodFade,
                               "Metres of ramp above lod_near over which the quad fades IN.")
                .def_readwrite("glow", &ParticleField::BillboardRepr::glow,
                               "> 0 gives this field its own bloom pyramid. 0 skips the whole chain "
                               "(what weather wants — 300k rain streaks have nothing to bloom).")
                .def_readwrite("glow_threshold", &ParticleField::BillboardRepr::glowThreshold,
                               "Bright-pass knee for this field's own pyramid. 0 = no bright pass.")
                .def_readwrite("splash_ring_width", &ParticleField::BillboardRepr::splashRingWidth,
                               "Annulus width as a fraction of the splash ring's radius (1 = a filled "
                               "disc). Only means anything with emitter.surface.splash_seconds > 0.")
                // ── 4c: the sprite slice ────────────────────────────────────
                .def_readwrite("alpha_over", &ParticleField::BillboardRepr::alphaOver,
                               "Composite premultiplied SRC_ALPHA-over instead of additive, so a "
                               "sprite OCCLUDES what is behind it. Nothing is sorted: draws go in "
                               "field order and, within a field, in SLOT order, so submit "
                               "back-to-front for correct blending.")
                .def_readwrite("lit", &ParticleField::BillboardRepr::lit,
                               "Per-particle radiance = colour x (ambient + sun x HG phase), from "
                               "the scene's own sun. One lobe per particle — no shadow ray, no "
                               "cluster walk.")
                .def_readwrite("lit_phase_g", &ParticleField::BillboardRepr::litPhaseG,
                               "Henyey-Greenstein asymmetry for that lobe. ~0.35 = the forward-ish "
                               "scattering of a water parcel; 0 = isotropic.")
                .def_readwrite("lit_ambient", &ParticleField::BillboardRepr::litAmbient,
                               "Ambient radiance FLOOR added to the scene's summed AmbientLights, "
                               "in the same linear units — how dark the shaded side of a sprite is "
                               "allowed to get. An IBL-lit scene carries no AmbientLight, so a "
                               "scale on it would be a scale on zero.")
                .def_readwrite("opacity", &ParticleField::BillboardRepr::opacity,
                               "Coverage scale in alpha_over mode, before the texture/procedural "
                               "falloff. Ignored when additive.")
                .def_readwrite("attribute_coverage", &ParticleField::BillboardRepr::attributeCoverage,
                               "In alpha_over mode, multiply each sprite's coverage by its own "
                               "attribute alpha (clamped to 0..1), so a simulation can thin a parcel "
                               "out as it ages. Off by default. Needs Config.attributes.")
                // ── Volumetric transport (plans/particle-volumetric-sprites) ─
                .def_readwrite("volume_extinction",
                               &ParticleField::BillboardRepr::volumeExtinction,
                               "Dim each sprite by the transmittance of the field's OWN DensityRepr "
                               "volume between it and the camera, as pow(T_cam, this). 1 is the "
                               "physically honest answer; >1 is a 'more dust' grade that does not "
                               "disturb sigma_per_particle (which the deferred fog march also "
                               "reads). 0 is an EXACT no-op — the shader takes a uniform branch "
                               "around the march. This is what puts DUST LANES across a nebula: "
                               "additive blending is orderless and therefore carries zero occlusion "
                               "information, and this is the occlusion, from the medium the same "
                               "particles collectively are. Needs DensityRepr on.")
                .def_readwrite("volume_shadow", &ParticleField::BillboardRepr::volumeShadow,
                               "Mix each sprite toward T_sun * (volume_ambient + volume_sun_gain * "
                               "HG(V.L)) — the transmittance from the sprite to the sun through the "
                               "same volume, times one phase lobe. 0 = unshadowed (the pre-change "
                               "look and an exact no-op), 1 = fully replace. This is the LIT RIM "
                               "and the self-shadowed interior. Needs DensityRepr on.")
                .def_readwrite("sun_geometry_shadow",
                               &ParticleField::BillboardRepr::sunGeometryShadow,
                               "Let the SCENE shadow the sprites, not only the field's own dust: "
                               "one ray query per particle toward the sun against the scene's "
                               "acceleration structure, folded into the same T_sun the volume "
                               "march produces. A wake under a ship's counter goes dark; a wake in "
                               "open water is unchanged. False by default and read only when "
                               "volume_shadow > 0, so nothing that predates the flag moves. WATER "
                               "IS NOT AN OCCLUDER (the ray steps past it) because the renderer "
                               "carries water on the opaque visibility mask, and glass and blended "
                               "geometry are culled outright. Needs VK_KHR_ray_query; without it "
                               "the sun term is silently the volume-only one.")
                .def_readwrite("volume_ambient", &ParticleField::BillboardRepr::volumeAmbient,
                               "Floor under the sun term, so the shadowed side of the volume does "
                               "not go black. Only read when volume_shadow > 0.")
                .def_readwrite("volume_sun_gain", &ParticleField::BillboardRepr::volumeSunGain,
                               "Scale on the sun's own contribution through T_sun. Unitless — it "
                               "multiplies the HG lobe (whose asymmetry is lit_phase_g), not a "
                               "radiance, because the sprite's colour already IS its radiance.")
                .def_readwrite("enabled", &ParticleField::BillboardRepr::enabled);

        // ── DensityRepr (world-anchored sigma_t volume the froxel pass reads) ─
        py::class_<ParticleField::DensityRepr>(cls, "DensityRepr")
                .def_readwrite("sigma_per_particle", &ParticleField::DensityRepr::sigmaPerParticle,
                               "Extinction (1/m) one particle contributes. Total optical mass is "
                               "N * sigma — a 300k weather field wants hundredths, not units.")
                .def_readwrite("albedo", &ParticleField::DensityRepr::albedo,
                               "Scattering albedo of THIS medium. Snow is bright; a rain curtain is dark.")
                .def_readwrite("anisotropy", &ParticleField::DensityRepr::anisotropy, "HG g for this medium.")
                .def_readwrite("center", &ParticleField::DensityRepr::center, "World centre of the volume box.")
                .def_readwrite("half_extent", &ParticleField::DensityRepr::halfExtent, "World half-size per axis.")
                .def_readonly("resolution", &ParticleField::DensityRepr::resolution,
                              "Voxels per axis — LATCHED at the first enable (set it via set_density_repr).")
                .def_readwrite("emissive_intensity", &ParticleField::DensityRepr::emissiveIntensity,
                               "HDR radiance scale of the analytic blackbody flame ramp. 0 = the exact "
                               "no-op (pure dust).")
                .def_readwrite("temp_bottom_k", &ParticleField::DensityRepr::tempBottomK)
                .def_readwrite("temp_top_k", &ParticleField::DensityRepr::tempTopK)
                .def_readwrite("temp_falloff", &ParticleField::DensityRepr::tempFalloff)
                .def_readwrite("enabled", &ParticleField::DensityRepr::enabled);

        // ── Spray (water thrown into the air, on the device) ──────────────────
        using SP = ParticleField::Spray;
        auto spray = py::class_<SP>(cls, "Spray",
                                    "Water thrown into the air: parcels of drops the renderer throws, moves, lights and "
                                    "draws far to near. `sources` are lines in the world, given afresh every frame "
                                    "(set_sources, or clear_sources and add_source); with an `ocean`, its breaking "
                                    "crests throw too (`crests`). The wind (`wind`, or the ocean's own) has a boundary "
                                    "layer, gusts and turbulence; a parcel leaves as sheets that keep the throw, is torn "
                                    "into drops in `breakup` seconds and carried off, the big drops falling out. It runs "
                                    "by the renderer's frame clock. Make one with ParticleField.create_spray. Vulkan only.");
        py::class_<SP::Source>(spray, "Source", "A line that throws water during one frame.")
                .def(py::init<>())
                .def_readwrite("a", &SP::Source::a, "The line's ends, world.")
                .def_readwrite("b", &SP::Source::b)
                .def_readwrite("prev_a", &SP::Source::prevA, "... and a frame ago; None: the same.")
                .def_readwrite("prev_b", &SP::Source::prevB)
                .def_readwrite("velocity", &SP::Source::velocity, "m/s, world: the throw at a")
                .def_readwrite("velocity_b", &SP::Source::velocityB, "... and at b.")
                .def_readwrite("rate", &SP::Source::rate, "Parcels a second, the whole line's.")
                .def_readwrite("water", &SP::Source::water, "m^2: the area one parcel's drops hide.")
                .def_readwrite("thickness", &SP::Source::thickness, "m: how far from the line they start.")
                .def_readwrite("spread", &SP::Source::spread, "A share of the speed, thrown any way.")
                .def_readwrite("ragged", &SP::Source::ragged, "0 an even sheet .. 1 jets and strands.")
                .def_readwrite("jet_width", &SP::Source::jetWidth, "m")
                .def_readwrite("drops", &SP::Source::drops, "A scale on drop_size.")
                .def_readwrite("life", &SP::Source::life, "A scale on lifetime.");
        py::class_<SP::Crests>(spray, "Crests", "What the sea's breaking crests throw.")
                .def_readwrite("enabled", &SP::Crests::enabled)
                .def_readwrite("rate", &SP::Crests::rate,
                               "Parcels a second from a square metre that breaks in full, in a gale (20 m/s).")
                .def_readwrite("water", &SP::Crests::water, "m^2 each.")
                .def_readwrite("lift", &SP::Crests::lift, "m/s, up off the lip of a high crest.")
                .def_readwrite("drops", &SP::Crests::drops, "A scale on drop_size.")
                .def_readwrite("extent", &SP::Crests::extent, "m: the side of the square round the view it looks for them in.")
                .def_readwrite("detail", &SP::Crests::detail, "m: past this it is drawn finer and thinner, until it is gone.")
                .def_readwrite("max_per_frame", &SP::Crests::maxPerFrame);
        py::class_<SP::Shore>(spray, "Shore", "What the sea throws up where a wave runs into steep rock, a wall or a pile that "
                                              "stands in it: along the line where the drawn water meets it, as a crest lands "
                                              "there, and by how high it stands. Harder in a gully. A beach throws none.")
                .def_readwrite("enabled", &SP::Shore::enabled)
                .def_readwrite("rate", &SP::Shore::rate,
                               "Parcels a second from a metre of rock struck by water that stands 1 m (with the square of that).")
                .def_readwrite("water", &SP::Shore::water, "m^2 each.")
                .def_readwrite("radius", &SP::Shore::radius, "m, a parcel as it leaves.")
                .def_readwrite("reach", &SP::Shore::reach, "How many times as high as it stands the water is thrown.")
                .def_readwrite("drops", &SP::Shore::drops, "A scale on drop_size.")
                .def_readwrite("detail", &SP::Shore::detail, "m: past this it is drawn by fewer, larger parcels.")
                .def_readwrite("max_per_frame", &SP::Shore::maxPerFrame);
        spray.def_readwrite("enabled", &SP::enabled)
                .def_property("sources", copyOf(&SP::sources), assignTo(&SP::sources), "This frame's lines (a copy: assign the list, or set_sources).")
                .def("clear_sources", [](SP& s) { s.sources.clear(); })
                .def("add_source", [](SP& s, const SP::Source& src) { s.sources.push_back(src); }, py::arg("source"))
                .def("set_sources",
                     [](SP& s, py::array_t<float, py::array::c_style | py::array::forcecast> t) {
                         if (t.ndim() != 2 || t.shape(1) != 26)
                             throw std::runtime_error("set_sources: expected an (n, 26) float32 array");
                         const auto n = t.shape(0);
                         s.sources.resize(static_cast<std::size_t>(n));
                         for (py::ssize_t i = 0; i < n; ++i) {
                             const float* r = t.data(i, 0);
                             auto&        o = s.sources[static_cast<std::size_t>(i)];
                             const auto   v = [&](int k) { return Vector3(r[k], r[k + 1], r[k + 2]); };
                             o.a         = v(0);
                             o.b         = v(3);
                             o.prevA     = v(6);
                             o.prevB     = v(9);
                             o.velocity  = v(12);
                             o.velocityB = v(15);
                             o.rate      = r[18];
                             o.water     = r[19];
                             o.thickness = r[20];
                             o.spread    = r[21];
                             o.ragged    = r[22];
                             o.jetWidth  = r[23];
                             o.drops     = r[24];
                             o.life      = r[25];
                         }
                     },
                     py::arg("rows"),
                     "This frame's lines as an (n, 26) array, a row each: a, b, prev_a, prev_b, velocity, velocity_b "
                     "(three each), rate, water, thickness, spread, ragged, jet_width, drops, life.")
                .def("set_panels",
                     [](SP& s, py::array_t<float, py::array::c_style | py::array::forcecast> t) {
                         if (t.ndim() != 2 || t.shape(1) != 12)
                             throw std::runtime_error("set_panels: expected an (n, 12) float32 array");
                         const auto n = t.shape(0);
                         s.panels.resize(static_cast<std::size_t>(n));
                         for (py::ssize_t i = 0; i < n; ++i) {
                             const float* r = t.data(i, 0);
                             auto&        o = s.panels[static_cast<std::size_t>(i)];
                             o.centre   = Vector3(r[0], r[1], r[2]);
                             o.u        = Vector3(r[3], r[4], r[5]);
                             o.v        = Vector3(r[6], r[7], r[8]);
                             o.velocity = Vector3(r[9], r[10], r[11]);
                         }
                     },
                     py::arg("rows"),
                     "What stands in the water's way this frame (a sail, a deck, a wall), at most 16 flat pieces, a row "
                     "each: centre, u and v (from the centre to the middle of two edges), velocity (m/s), three each. What "
                     "comes against one stays on the side it came from and runs off.")
                .def_property_readonly("crests", [](SP& s) { return &s.crests; }, py::return_value_policy::reference_internal)
                .def_property_readonly("shore", [](SP& s) { return &s.shore; }, py::return_value_policy::reference_internal)
#ifdef THREEPP_PY_HAS_VULKAN
                .def_readwrite("ocean", &SP::ocean, "The sea it leaves and falls back on; None: water_level.")
#endif
                .def_readwrite("water_level", &SP::waterLevel, "World y, where there is no ocean.")
                .def_readwrite("wind", &SP::wind, "m/s at 10 m; zero: the ocean's.")
                .def_readwrite("gusts", &SP::gusts, "A share of the wind.")
                .def_readwrite("turbulence", &SP::turbulence, "A share of the wind.")
                .def_readwrite("turbulence_length", &SP::turbulenceLength, "m, the larger swirls.")
                .def_readwrite("gravity", &SP::gravity)
                .def_readwrite("sheet_size", &SP::sheetSize, "mm: what it leaves as.")
                .def_readwrite("drop_size", &SP::dropSize, "mm, the median once torn up.")
                .def_readwrite("drop_spread", &SP::dropSpread, "Of its logarithm.")
                .def_readwrite("breakup", &SP::breakup, "s")
                .def_readwrite("shelter", &SP::shelter, "Drag / (1 + shelter x the spray's extinction, 1/m).")
                .def_readwrite("lifetime", &SP::lifetime, "s")
                .def_readwrite("lifetime_jitter", &SP::lifetimeJitter)
                .def_readwrite("radius", &SP::radius, "m, a parcel as it leaves.")
                .def_readwrite("mist_growth", &SP::mistGrowth, "m/s, the fine ones spreading.")
                .def_readwrite("drop_growth", &SP::dropGrowth, "m/s, the heavy ones.")
                .def_readwrite("shutter", &SP::shutter, "s a drop is drawn out over along its way (default 1/250).")
                .def_readwrite("drawn_out", &SP::drawnOut,
                               "How far the wind draws fine spray out: radii added to each end of a wisp by half its life.")
                .def_readwrite("min_pixels", &SP::minPixels, "The least a sprite is drawn across.")
                .def_readwrite("focus", &SP::focus,
                               "The middle of the light grid, world; None: where the sources are, else ahead of the view.")
                .def_readwrite("light_extent", &SP::lightExtent, "m, the grid's sides.")
                .def_readwrite("light_resolution", &SP::lightResolution, "Voxels along the longest side (latched).");

        // ── GridSmoke (a smoke solved on the device over the DensityRepr's box) ─
        using GS = ParticleField::GridSmoke;
        auto gsmoke = py::class_<GS>(cls, "GridSmoke",
                                     "An Eulerian smoke solved on the device over the field's DensityRepr box: the "
                                     "velocity on the cells' faces, MacCormack advection, vorticity confinement and a "
                                     "Jacobi pressure projection, the air on half as many cells per axis as the smoke. "
                                     "Make one with ParticleField.create_grid_smoke and set "
                                     "`time` (the application's clock, seconds) every frame; the renderer runs the whole "
                                     "steps owed since the last frame. Sources, colliders and boxes are in WORLD space. "
                                     "FIRE: a source's `fuel` burns where the air is hot enough and has oxygen left, "
                                     "turning into heat, soot and gas (the burn parameters below); with "
                                     "density_repr.emissive_intensity > 0 the soot glows at the solver's own "
                                     "temperature. Vulkan only.");

        py::class_<GS::Source>(gsmoke, "Source")
                .def(py::init<>())
                .def_readwrite("position", &GS::Source::position, "World position (m).")
                .def_readwrite("radius", &GS::Source::radius, "m")
                .def_readwrite("density", &GS::Source::density, "Density added per second at the centre.")
                .def_readwrite("temperature", &GS::Source::temperature,
                               "Temperature added per second at the centre (buoyancy lifts it).")
                .def_readwrite("fuel", &GS::Source::fuel,
                               "Fuel added per second at the centre (0: a smoke source). Unburnt fuel is carried by "
                               "the air and renders nothing; it burns where the air is hotter than "
                               "GridSmoke.ignition_temperature, so a cold fuel source needs a spark (any hot source).")
                .def_readwrite("velocity", &GS::Source::velocity,
                               "m/s the air at the source is pulled toward. A PULL, not a fan: air crossing the ball "
                               "faster than about 1 / velocity_blend keeps most of its own speed, so a jet fed this "
                               "way carries a fraction of the momentum it names. A fan or a rotor is `force`.")
                .def_readwrite("velocity_blend", &GS::Source::velocityBlend, "1/s: how hard it is pulled.")
                .def_readwrite("noise", &GS::Source::noise, "0..1 raggedness of the emission.")
                .def_readwrite("force", &GS::Source::force,
                               "N pushed into the air in the ball (of GridSmoke.AIR_DENSITY), spread by the same "
                               "weight as the rates: the air leaves with this momentum however fast it crosses. A "
                               "fan, a rotor (thrust T pushes its air with -T along the rotor's axis; the wake is "
                               "then the solver's), a nozzle. The weight is heaviest at the centre: for a rotor of "
                               "radius R a ball of about 1.7 R makes momentum theory's far wake, "
                               "2 sqrt(T / (2 rho pi R^2)). Give the ball a few air cells (two voxels each) of "
                               "radius; force inside a collider or a wall is lost.");

        py::class_<GS::Collider>(gsmoke, "Collider",
                                 "A capsule from a to b (a == b is a sphere). Set velocity to the body's own motion, "
                                 "or it stands still for the smoke.")
                .def(py::init<>())
                .def_readwrite("a", &GS::Collider::a)
                .def_readwrite("b", &GS::Collider::b)
                .def_readwrite("radius", &GS::Collider::radius, "m")
                .def_readwrite("velocity", &GS::Collider::velocity, "m/s of its surface.");

        py::class_<GS::Box>(gsmoke, "Box", "An axis-aligned block: a wall, a floor slab, a crate.")
                .def(py::init<>())
                .def_readwrite("min", &GS::Box::min)
                .def_readwrite("max", &GS::Box::max)
                .def_readwrite("velocity", &GS::Box::velocity, "m/s of its surface.");

        gsmoke
                .def_readwrite("enabled", &GS::enabled)
                .def_readwrite("time", &GS::time, "The solver's clock (s). Set it every frame.")
                .def_readwrite("step_dt", &GS::stepDt, "Fixed solver step (s).")
                .def_readwrite("max_steps_per_frame", &GS::maxStepsPerFrame,
                               "Beyond this many steps owed in one frame the plume runs slow instead of stalling.")
                .def_readwrite("paused", &GS::paused,
                               "Hold the solver: no steps while True, and the time that passes is not owed when it "
                               "resumes. What the field holds stays drawn, frozen; a paused field that holds no smoke "
                               "costs nothing. A field with no source whose empty air cannot move sleeps by itself; "
                               "one in eddies (turbulence > 0), or with a solid floor, collider or box in a wind, keeps "
                               "stepping its empty air, so pause it until its smoke starts (the smoke then starts in "
                               "the plain wind).")
                .def_readwrite("pressure_iterations", &GS::pressureIterations)
                .def_readwrite("buoyancy", &GS::buoyancy, "m/s^2 per unit temperature.")
                .def_readwrite("weight", &GS::weight, "m/s^2 per unit density (sinks).")
                .def_readwrite("dissipation", &GS::dissipation, "1/s, density decay.")
                .def_readwrite("cooling", &GS::cooling,
                               "1/s, temperature decay. A fire wants about 2: that is where a flame's soot stops "
                               "glowing and its smoke goes dark (0.9, a smoke plume's, keeps it glowing for metres).")
                .def_readwrite("vorticity", &GS::vorticity, "1/s, confinement strength (0 = off).")
                .def_readwrite("damping", &GS::damping, "1/s, drag pulling the air toward the wind.")
                .def_readwrite("max_speed", &GS::maxSpeed, "m/s cap on each component of the air's velocity.")
                .def_readwrite("sigma", &GS::sigma, "Extinction (1/m) of density 1.")
                .def_readwrite("boundary_fade", &GS::boundaryFade,
                               "Share of the box, from each open face inward, over which smoke fades out instead "
                               "of being cut flat (0 = off).")
                .def_readwrite("wind", &GS::wind,
                               "m/s, the air outside the box: the box starts with it, air coming in brings it, the "
                               "drag pulls toward it, and walls and colliders turn it.")
                .def_readwrite("turbulence", &GS::turbulence,
                               "m/s, rms per axis: the eddies the wind brings (near the ground about a tenth of the "
                               "wind). They ride the wind and tear a plume; 0 = smooth air.")
                .def_readwrite("turbulence_scale", &GS::turbulenceScale, "m, the size of those eddies.")
                .def_readwrite("ignition_temperature", &GS::ignitionTemperature,
                               "Temperature units: fuel burns only where the air is hotter than this.")
                .def_readwrite("burn_rate", &GS::burnRate,
                               "1/s: the share of the fuel that can burn (what the cell's oxygen allows) that burns "
                               "each second.")
                .def_readwrite("heat_release", &GS::heatRelease, "Temperature units per unit of fuel burned.")
                .def_readwrite("soot_yield", &GS::sootYield, "Smoke density per unit of fuel burned.")
                .def_readwrite("oxygen_per_fuel", &GS::oxygenPerFuel,
                               "Share of a cell's oxygen one unit of fuel uses: a cell of fresh air burns "
                               "1 / oxygen_per_fuel of fuel. Air coming in through an open face is fresh; a closed "
                               "room's runs out and its fire goes out with fuel left over.")
                .def_readwrite("expansion", &GS::expansion,
                               "Gas released per unit of fuel burned, as a share of the cell's volume: the pressure "
                               "projection pushes it out of the flame. Needs an open face to go to; leave it 0 in a box "
                               "closed on every side.")
                .def_readwrite("temperature_scale", &GS::temperatureScale,
                               "Kelvin per temperature unit above the ambient (GridSmoke.AMBIENT_KELVIN): the "
                               "temperature the soot's glow sees.")
                .def_readwrite("light_scale", &GS::lightScale,
                               "The fire's light on its surroundings, as a share of the physical one (default 1; 0: "
                               "the fire lights nothing). A glowing field lights the walls, the floor and the smoke "
                               "round it by itself: its glow is summed over each eighth of the box every frame, and "
                               "each eighth that glows becomes a point light at the centre of its glow, as strong as "
                               "the glow radiates, falling off as the inverse square. The lights are the renderer's, "
                               "never in the scene, and follow the flames a couple of frames late.")
                .def_readwrite("light_cast_shadow", &GS::lightCastShadow,
                               "The fire's lights cast shadows (default True), as a PointLight's cast_shadow: where "
                               "the device traces rays every lamp's shadow is traced; with shadow maps a lamp gets a "
                               "map only when it casts shadows.")
                .def_readwrite("solid_floor", &GS::solidFloor, "The bottom face of the box is a wall.")
                .def_property(
                        "sources",
                        [](const GS& g) {
                            py::list l;
                            for (const auto& s : g.sources) l.append(s);
                            return l;
                        },
                        [](GS& g, const py::iterable& items) {
                            std::vector<GS::Source> v;
                            for (const auto& h : items) v.push_back(h.cast<GS::Source>());
                            g.sources = std::move(v);
                        },
                        "The emitters (the first 16 are used). The getter returns COPIES: assign a whole list "
                        "(`gs.sources = [s]`) after changing one.")
                .def_property(
                        "colliders",
                        [](const GS& g) {
                            py::list l;
                            for (const auto& c : g.colliders) l.append(c);
                            return l;
                        },
                        [](GS& g, const py::iterable& items) {
                            std::vector<GS::Collider> v;
                            for (const auto& h : items) v.push_back(h.cast<GS::Collider>());
                            g.colliders = std::move(v);
                        },
                        "Moving capsules that stir the air (the first 64 are used). COPIES: assign a whole list.")
                .def_property(
                        "boxes",
                        [](const GS& g) {
                            py::list l;
                            for (const auto& b : g.boxes) l.append(b);
                            return l;
                        },
                        [](GS& g, const py::iterable& items) {
                            std::vector<GS::Box> v;
                            for (const auto& h : items) v.push_back(h.cast<GS::Box>());
                            g.boxes = std::move(v);
                        },
                        "Walls (the first 128 are used). COPIES: assign a whole list.");
        // The air's own temperature (K), which temperature 0 stands for.
        gsmoke.attr("AMBIENT_KELVIN") = GS::kAmbientKelvin;
        // The air a source's force pushes (kg/m^3).
        gsmoke.attr("AIR_DENSITY") = GS::kAirDensity;

        // ── EmitterParams (Ownership.Renderer's closed form) ────────────────
        auto emitter = py::class_<ParticleField::EmitterParams>(cls, "EmitterParams");

        py::class_<ParticleField::EmitterParams::Surface>(emitter, "Surface")
                .def(py::init<>())
                .def_readwrite("enabled", &ParticleField::EmitterParams::Surface::enabled,
                               "Solve each slot's landing against a top-down height bake of the scene, "
                               "inside the same closed form. Snow rests; rain splashes.")
                .def_readwrite("extent", &ParticleField::EmitterParams::Surface::extent,
                               "Half-size of the square bake footprint (field-local m). 0 = use "
                               "spawn_half_extent.xz, which is also the toroidal wrap period.")
                .def_readwrite("resolution", &ParticleField::EmitterParams::Surface::resolution,
                               "Texels per axis, clamped to [16, 1024]. Sampled NEAREST by design.")
                .def_readwrite("search_top", &ParticleField::EmitterParams::Surface::searchTop)
                .def_readwrite("search_bottom", &ParticleField::EmitterParams::Surface::searchBottom,
                               "Vertical search band, field-local. top == bottom = derive it.")
                .def_readwrite("bias", &ParticleField::EmitterParams::Surface::bias,
                               "Metres above the baked surface the particle CENTRE rests; ~its own size.")
                .def_readwrite("rest_seconds", &ParticleField::EmitterParams::Surface::restSeconds)
                .def_readwrite("rest_jitter", &ParticleField::EmitterParams::Surface::restJitter)
                .def_readwrite("fade_seconds", &ParticleField::EmitterParams::Surface::fadeSeconds)
                .def_readwrite("splash_seconds", &ParticleField::EmitterParams::Surface::splashSeconds,
                               "> 0 makes a landed drop an expanding flat RING for this long instead "
                               "of resting. Drawn by the billboard representation.")
                .def_readwrite("splash_grow", &ParticleField::EmitterParams::Surface::splashGrow,
                               "Ring radius at the end of the splash, in multiples of the drop radius.");

        emitter
                .def(py::init<>())
                .def_readwrite("spawn_center", &ParticleField::EmitterParams::spawnCenter,
                               "Birth region centre, FIELD-LOCAL.")
                .def_readwrite("spawn_half_extent", &ParticleField::EmitterParams::spawnHalfExtent,
                               "Birth region half-size. A thin slab is an emission plane — author "
                               "snow/rain as a slab at the TOP with lifetime = height / speed, not as "
                               "a box the size of the volume.")
                .def_readwrite("velocity", &ParticleField::EmitterParams::velocity, "Initial velocity (m/s).")
                .def_readwrite("speed_spread", &ParticleField::EmitterParams::speedSpread,
                               "Isotropic per-particle perturbation of the velocity (m/s).")
                .def_readwrite("accel", &ParticleField::EmitterParams::accel,
                               "Constant acceleration (m/s^2). Falling snow and rain use ZERO — they "
                               "are at terminal velocity.")
                .def_readwrite("wind", &ParticleField::EmitterParams::wind,
                               "Uniform horizontal drift (m/s), summed with velocity. Usually animated.")
                .def_readwrite("drift_amplitude", &ParticleField::EmitterParams::driftAmplitude, "metres")
                .def_readwrite("drift_frequency", &ParticleField::EmitterParams::driftFrequency,
                               "Hz of the slowest term.")
                .def_readwrite("drift_growth", &ParticleField::EmitterParams::driftGrowth,
                               "0 = constant, 1 = ramps in over the life.")
                .def_readwrite("drift_scale", &ParticleField::EmitterParams::driftScale,
                               "Metres of spatial wavelength (turns wobble into travelling gusts); "
                               "0 = per-slot phase only.")
                .def_readwrite("lifetime", &ParticleField::EmitterParams::lifetime,
                               "Slot repeat period (s). It has to CONTAIN the whole story: fall, land, "
                               "rest/splash, fade.")
                .def_readwrite("lifetime_jitter", &ParticleField::EmitterParams::lifetimeJitter)
                .def_readwrite("duty_cycle", &ParticleField::EmitterParams::dutyCycle,
                               "Alive fraction of the period, (0,1].")
                .def_readwrite("size", &ParticleField::EmitterParams::size,
                               "Per-particle radius in METRES, written into w. Sizes here are metres, "
                               "not pixels — a 2.4 cm proxy centimetres from the lens paints 150 px.")
                .def_readwrite("size_jitter", &ParticleField::EmitterParams::sizeJitter)
                .def_readwrite("follow", &ParticleField::EmitterParams::follow,
                               "Wrap the field toroidally into a lateral box centred on "
                               "set_follow_center() — weather instead of a patch. The wrap PERIOD is "
                               "2 * spawn_half_extent.xz, so author the slab accordingly. Y is never "
                               "wrapped.")
                .def_readwrite("follow_snap", &ParticleField::EmitterParams::followSnap,
                               "Lattice (m) the follow centre is snapped to; 0 = no snapping. Choose an "
                               "integer number of density voxels when the field also carries a "
                               "DensityRepr, or the haze visibly swims.")
                .def_readwrite("surface", &ParticleField::EmitterParams::surface,
                               "Analytic landing (rest / splash) against a baked height map.")
                .def_readwrite("seed", &ParticleField::EmitterParams::seed);

        // ── the field itself ────────────────────────────────────────────────
        cls
                .def_static("create", &ParticleField::create, py::arg("config"),
                            "Create a field at its FINAL capacity (never resized — see Config.capacity). "
                            "Raises ValueError on capacity == 0.")
                .def_property_readonly("config", &ParticleField::config, py::return_value_policy::copy,
                                       "A COPY of what the field was created with.")
                .def_property_readonly("capacity", &ParticleField::capacity)
                .def_property_readonly("live_count", &ParticleField::liveCount)
                .def("set_live_count", &ParticleField::setLiveCount, py::arg("n"),
                     "Park a field with 0 (it stays in the scene and costs one entry, and the emit "
                     "dispatch is skipped) or, on a HostRing field, cap the live prefix.")

                // ── Ownership.Renderer half ─────────────────────────────────
                .def("set_emitter", &ParticleField::setEmitter, py::arg("params"),
                     "Install the closed-form trajectory the device emitter evaluates. Free to call "
                     "every frame (O(1) bytes, published as push constants), so animating the wind "
                     "costs nothing. Raises on a HostRing / Interop field.")
                .def_property_readonly("emitter", &ParticleField::emitter, py::return_value_policy::copy,
                                       "A COPY of the current parameters — mutate it and hand it back "
                                       "to set_emitter().")
                .def("set_emitter_time", &ParticleField::setEmitterTime,
                     py::arg("time_sec"), py::arg("dt_sec"),
                     "Advance the emitter to ABSOLUTE time (not a delta): the trajectory is closed "
                     "form in t, so any t is valid in any order and a capture may seek with no "
                     "warm-up. dt_sec is the interval the motion vectors are taken over — pass the "
                     "frame's own delta, or 0 to freeze the field for a still.")
                .def_property_readonly("emitter_time", &ParticleField::emitterTime)
                .def_property_readonly("emitter_dt", &ParticleField::emitterDt)
                .def("set_follow_center", &ParticleField::setFollowCenter, py::arg("world_center"),
                     "Move the centre of the toroidal follow box — pass the CAMERA's world position "
                     "(weather that follows anything else is not weather). Snapped to "
                     "emitter.follow_snap here; read the snapped point back from follow_center.")
                .def_property_readonly("follow_center", &ParticleField::followCenter, py::return_value_policy::copy,
                                       "The SNAPPED centre — use this, not the raw camera position, to "
                                       "place anything that must agree with the wrap box (above all "
                                       "density_repr.center).")

                // ── representations ─────────────────────────────────────────
                .def("set_mesh_repr",
                     [](ParticleField& f, std::shared_ptr<BufferGeometry> geometry, const py::object& material) {
                         f.setMeshRepr(std::move(geometry), as_material(material));
                     },
                     py::arg("geometry"), py::arg("material"),
                     "Draw every live particle as a lit proxy in the G-buffer — ONE indirect draw. "
                     "`material` also becomes the field's Mesh material, which is what keeps the "
                     "shading in step. Vulkan only.")
                .def_property_readonly("mesh_repr", [](ParticleField& f) { return &f.meshRepr(); },
                                       py::return_value_policy::reference_internal)
                .def("set_billboard_repr",
                     [](ParticleField& f, const Color& hot, const Color& cool, float intensity, float size_scale) {
                         f.setBillboardRepr(hot, cool, intensity, size_scale);
                     },
                     py::arg("hot"), py::arg("cool"), py::arg("intensity") = 1.f, py::arg("size_scale") = 1.f,
                     "Draw every live particle as one camera-facing ADDITIVE quad, composited after "
                     "the upscalers (so it is outside TAA and is NOT exposed by auto-exposure — scale "
                     "intensity with the scene exposure by hand). Vulkan only.")
                .def_property_readonly("billboard_repr", [](ParticleField& f) { return &f.billboardRepr(); },
                                       py::return_value_policy::reference_internal)
                .def("set_density_repr",
                     [](ParticleField& f, const Vector3& center, const Vector3& half_extent,
                        float sigma_per_particle, std::uint32_t resolution) {
                         f.setDensityRepr(center, half_extent, sigma_per_particle, resolution);
                     },
                     py::arg("center"), py::arg("half_extent"), py::arg("sigma_per_particle"),
                     py::arg("resolution") = 128u,
                     "Scatter the field once per frame into a world-anchored extinction volume every "
                     "view's froxel pass then samples — the haze a snowfall or a rain curtain adds. "
                     "`resolution` is LATCHED the frame the volume is allocated. Vulkan only.")
                .def_property_readonly("density_repr", [](ParticleField& f) { return &f.densityRepr(); },
                                       py::return_value_policy::reference_internal)

                // ── a solved smoke ──────────────────────────────────────────
                .def_static("create_grid_smoke", &ParticleField::createGridSmoke, py::arg("center"),
                            py::arg("half_extent"), py::arg("resolution") = 192u,
                            "A field whose density is a smoke solved on the device (see GridSmoke) over the world "
                            "box center +- half_extent, `resolution` smoke cells per axis over half as many air "
                            "cells (latched at the first frame; 192 is a good plume, 256 a hero shot at about "
                            "0.6 GB). The box, albedo, phase "
                            "function and the glow's intensity stay in density_repr. Vulkan only.")
                .def_property_readonly("grid_smoke", [](ParticleField& f) { return &f.gridSmoke(); },
                                       py::return_value_policy::reference_internal,
                                       "The solver's settings, live (a reference, not a copy).")
                .def("reset_grid_smoke", &ParticleField::resetGridSmoke,
                     "Throw the solved state away (zero density, velocity and pressure) and restart the clock at "
                     "grid_smoke.time.")

                // ── thrown water ────────────────────────────────────────────
                .def_static("create_spray", &ParticleField::createSpray, py::arg("capacity") = 400'000u,
                            "Water thrown into the air (see Spray): a device-side pool of at most `capacity` parcels "
                            "of drops, thrown by the lines in spray.sources and by the breaking crests of "
                            "spray.ocean, torn up and carried by the wind, lit by the sun and the lamps through itself and drawn "
                            "far to near. Vulkan only.")
                .def_property_readonly("spray", [](ParticleField& f) { return &f.spray(); },
                                       py::return_value_policy::reference_internal,
                                       "The spray's settings, live (a reference, not a copy).")
                .def("reset_spray", &ParticleField::resetSpray,
                     "Every parcel gone, and the random streams from the start.")

                // ── Ownership.HostRing half ─────────────────────────────────
                .def("submit",
                     [](ParticleField& f, py::array_t<float, py::array::c_style | py::array::forcecast> data,
                        float dt) {
                         if (data.ndim() != 2 || data.shape(1) != 4)
                             throw std::runtime_error("submit: expected an (n, 4) float32 array of "
                                                      "(x, y, z, w) positions");
                         const auto n = static_cast<std::uint32_t>(data.shape(0));
                         f.submit(data.data(), n, dt);
                     },
                     py::arg("positions"), py::arg("dt") = 0.f,
                     "Point a HostRing field at n positions as an (n, 4) float32 array — xyz plus w, "
                     "which is the radius under WSemantic.Radius and is the DEAD sentinel when "
                     "negative under either. One memcpy, no per-particle loop. n > capacity is "
                     "clamped; also sets the live count. Raises on a Renderer / Interop field. "
                     "`dt` is the step this submit advanced the pool over, read only by the "
                     "velocity stretch under Config.host_stable_slots (0 = assume 1/60 s).")
                .def("set_orientations",
                     [](ParticleField& f, py::array_t<float, py::array::c_style | py::array::forcecast> quats) {
                         if (quats.ndim() != 2 || quats.shape(1) != 4)
                             throw std::runtime_error("set_orientations: expected an (n, 4) float32 array "
                                                      "of (x, y, z, w) quaternions");
                         f.setOrientations(quats.data(), static_cast<std::uint32_t>(quats.shape(0)));
                     },
                     py::arg("quaternions"),
                     "Per-particle orientation as (n, 4) float32 quaternions in (x, y, z, w) order. "
                     "Requires Config.orientations. WRITE-ONCE by contract: the device buffer is not "
                     "ringed, so this is authored with the field, not animated.")
                .def("set_attributes",
                     [](ParticleField& f, py::array_t<float, py::array::c_style | py::array::forcecast> rgba) {
                         if (rgba.ndim() != 2 || rgba.shape(1) != 4)
                             throw std::runtime_error("set_attributes: expected an (n, 4) float32 "
                                                      "array of (r, g, b, a)");
                         f.setAttributes(rgba.data(), static_cast<std::uint32_t>(rgba.shape(0)));
                     },
                     py::arg("rgba"),
                     "Per-particle appearance as (n, 4) float32 (r, g, b, a): rgb is LINEAR HDR "
                     "radiance in the same domain BillboardRepr.color_hot is authored in, a is "
                     "reserved for the phase-2 alpha-over opacity. Requires Config.attributes.\n\n"
                     "WRITE-ONCE by contract, exactly like set_orientations: the device buffer is "
                     "not ringed, so rewriting it while frames are in flight is a host write to "
                     "memory the GPU may be reading. A sim that needs colours EVERY frame wants the "
                     "interop leg — enable_particle_field_interop hands back a second handle for "
                     "this buffer and the foreign kernel writes it device-to-device.\n\n"
                     "THROWS on an Ownership.Interop field that is not in host_fallback().")
                .def_property_readonly("host_fallback", &ParticleField::hostFallback,
                                       "True when an Interop field had to fall back to the host path "
                                       "(this device cannot export memory to a foreign API), which "
                                       "makes submit() legal on it.")
                .def("__repr__", [](const ParticleField& f) {
                    return "<threepp.ParticleField name='" + f.name + "' capacity=" +
                           std::to_string(f.capacity()) + " live=" + std::to_string(f.liveCount()) + ">";
                });
    }

}// namespace threepp_py
