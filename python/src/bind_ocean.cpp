// FFT-displaced ocean: DisplacedMesh + the ready-made Ocean convenience type.
//
// Gated on the Vulkan backend (THREEPP_PY_HAS_VULKAN). The FFT/displace/foam
// pipeline that turns these surfaces into water lives entirely in the Vulkan
// renderer, and the lib only compiles DisplacedMesh/Ocean when
// THREEPP_WITH_VULKAN is ON — so on a GL-only build tp.Ocean / tp.DisplacedMesh
// are simply absent, the same convention as tp.VulkanRenderer (check
// tp.HAS_VULKAN before constructing one).
//
// Surface exposed: the wave Params, the adaptive-density MeshWarp, the CPU
// height sampler, the vessels' footprints (HullExclusion: the hull displaces the
// water, on its own waterline plane) and the wake field, where what a vessel
// leaves on the water lives (VesselWash). The mesh-level hull_exclusion is
// vessel 0; mesh.vessel(i) hands out a DisplacedMesh.Vessel for any of the
// MAX_VESSELS.
#include "bindings.hpp"

#include <pybind11/stl.h>

#include <memory>
#include <vector>

#include "threepp/scenes/Weather.hpp"

namespace threepp_py {

    namespace {

        // tp.RainCell and tp.Weather: renderer-free, so bound on every build.
        // Registered at the top of init_ocean, before init_render and
        // init_vulkan, so Ocean.set_weather and MarineRadar.weather see the
        // Python names when their signatures are baked.
        void bindWeather(py::module_& m) {
            using namespace threepp;
            py::class_<RainCell>(m, "RainCell",
                                 "A rain shower: a column of rain from the sea up to `top`, with a Gaussian "
                                 "rain-rate profile across (sigma = radius) peaking at rain_rate mm/h, moving at "
                                 "`velocity` (m/s, x and z used).")
                    .def(py::init([](float x, float z, float radius, float top, float rate, float vx, float vz) {
                             RainCell c;
                             c.centre.set(x, 0.f, z);
                             c.velocity.set(vx, 0.f, vz);
                             c.radius = radius;
                             c.top = top;
                             c.rainRate = rate;
                             return c;
                         }),
                         py::arg("x"), py::arg("z"), py::arg("radius") = 300.f, py::arg("top") = 1500.f,
                         py::arg("rain_rate") = 8.f, py::arg("vx") = 0.f, py::arg("vz") = 0.f)
                    .def_readwrite("centre", &RainCell::centre, "x, z at time 0; y unused")
                    .def_readwrite("velocity", &RainCell::velocity, "m/s; x, z used")
                    .def_readwrite("radius", &RainCell::radius)
                    .def_readwrite("top", &RainCell::top, "world y")
                    .def_readwrite("rain_rate", &RainCell::rainRate, "mm/h at the centre")
                    .def("centre_at", &RainCell::centreAt, py::arg("time"), "The centre at scenario time `time` (s).");

            py::class_<Weather, std::shared_ptr<Weather>>(
                    m, "Weather",
                    "The weather of a scene in physical units, a pure function of scenario time: one object "
                    "shared by everything that derives an effect from it. Ocean.set_weather(w) takes its wind, "
                    "fetch and swell; MarineRadar.weather = w makes the radar read its sea state and rain.")
                    .def(py::init<>())
                    .def_readwrite("wind_speed", &Weather::windSpeed, "Wind at 10 m, m/s.")
                    .def_readwrite("wind_theta", &Weather::windTheta,
                                   "Direction the wind blows TOWARD (radians, (cos, sin) in world XZ), as Ocean.")
                    .def_readwrite("fetch", &Weather::fetch, "m of open water upwind; 0 = a fully developed sea.")
                    .def_readwrite("swell_height", &Weather::swellHeight, "Significant height of the swell, m.")
                    .def_readwrite("swell_period", &Weather::swellPeriod, "s")
                    .def_readwrite("swell_theta", &Weather::swellTheta, "Direction the swell travels toward, radians.")
                    .def_property("rain", [](const Weather& w) { return w.rain; },
                                  [](Weather& w, const std::vector<RainCell>& v) { w.rain = v; },
                                  "List of RainCell (a copy: assign a new list to change it).")
                    .def("significant_wave_height", &Weather::significantWaveHeight,
                         "Significant wave height (m) of the sea this wind, fetch and swell raise: the analytic "
                         "height of the ocean's spectrum.")
                    .def("rain_rate_at", &Weather::rainRateAt, py::arg("x"), py::arg("z"), py::arg("time"),
                         "Rain rate (mm/h) at the surface point (x, z) at `time`: the cells' sum.");
        }

    }// namespace

}// namespace threepp_py

#ifdef THREEPP_PY_HAS_VULKAN

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <tuple>
#include <vector>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/marine/VesselWash.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Ocean.hpp"

using namespace threepp;

namespace threepp_py {

    namespace {

        // Python's handle on one of a DisplacedMesh's vessels. Holds the mesh,
        // so a handle kept in a script keeps its ocean alive.
        struct VesselRef {
            std::shared_ptr<DisplacedMesh> mesh;
            uint32_t index = 0;
        };

    }// namespace

    void init_ocean(py::module_& m) {

        bindWeather(m);

        // ---- DisplacedMesh ---------------------------------------------------
        // Bound as a subclass of the already-registered Mesh: Mesh is a
        // non-virtual base of DisplacedMesh, so the concrete Object3D API bound
        // on Mesh (position/rotation/add/...) is inherited safely — same pattern
        // as InstancedMesh (see bind_objects.cpp).
        auto displaced = py::class_<DisplacedMesh, Mesh, std::shared_ptr<DisplacedMesh>>(m, "DisplacedMesh");

        // The three-cascade wave field knobs (DisplacedMesh::Params).
        py::class_<DisplacedMesh::Params>(displaced, "Params")
                .def_readwrite("tile_size_0", &DisplacedMesh::Params::tileSize0,
                               "Cascade-0 world tile (m); the largest swell wavelength. Must be > 0.")
                .def_readwrite("tile_size_1", &DisplacedMesh::Params::tileSize1, "Cascade-1 tile (m); 0 disables.")
                .def_readwrite("tile_size_2", &DisplacedMesh::Params::tileSize2, "Cascade-2 tile (m); 0 disables.")
                .def_readwrite("wind_theta", &DisplacedMesh::Params::windTheta,
                               "Direction the wind blows TOWARD (radians, (cos, sin) in world XZ, 0 = toward +X); "
                               "the waves run that way (the measured Donelan-Hamilton-Hui / Banner spreading).")
                .def_readwrite("wind_speed", &DisplacedMesh::Params::windSpeed,
                               "Wind speed (m/s); the dominant wave-height lever (Phillips amplitude ~ V^4).")
                .def_readwrite("fetch", &DisplacedMesh::Params::fetch,
                               "Fetch (m of open water upwind). 0 = fully developed Phillips/PM sea (long swell, "
                               "peak ~8 V^2/g). Finite = JONSWAP young sea: shorter, steeper waves with more "
                               "energy at the 10-40 m scale and less swell; 20e3-40e3 reads as a coastal sea. "
                               "Live-tunable; saturates at ~1600 V^2.")
                .def_readwrite("cwm", &DisplacedMesh::Params::cwm,
                               "Choppy Wave Model (default True): choppiness 1, the first-order Lagrangian "
                               "surface of Nouguier, Guerin and Chapron 2009, with a per-vertex fold limiter; "
                               "where a crest is steep it is drawn sharper still (the crest sharpness). False is "
                               "the historical chop (choppiness). THREEPP_OCEAN_CWM=1/0 overrides it. Live-tunable.")
                .def_readwrite("bound_waves", &DisplacedMesh::Params::boundWaves,
                               "Second-order bound harmonics (default True): sharper crests, flatter troughs "
                               "(Longuet-Higgins 1963, Tayfun 1980), exaggerated on steep crests and held at the "
                               "Stokes limit; none on a cascade given with set_external_cascade. "
                               "THREEPP_OCEAN_BOUND_WAVES=1/0 overrides it.")
                .def_readwrite("short_wave_spectrum", &DisplacedMesh::Params::shortWaveSpectrum,
                               "The measured short-wave spectrum (default False, the Phillips tail alone): adds "
                               "Elfouhaily et al.'s (1997) wind-dependent short waves, so the sea's slopes reach "
                               "Cox and Munk's at the wind it is given. Covers the part no texel "
                               "holds. Read when the renderer first sees the ocean: set it before the first frame. "
                               "THREEPP_OCEAN_SHORT_WAVE_SPECTRUM=1/0 overrides it.")
                .def_readwrite("wave_reflections", &DisplacedMesh::Params::waveReflections,
                               "The water's mirror ray shades the wave it meets as water instead of passing "
                               "through it to the seabed (default False): no dark slits along steep crests. "
                               "Live-tunable; THREEPP_OCEAN_WAVE_REFLECTIONS=1/0 overrides it.")
                .def_readwrite("swell_height", &DisplacedMesh::Params::swellHeight,
                               "Significant height (m) of an optional swell added to the wind sea; 0 = none. "
                               "Drawn on cascade 0 only: its peak wavelength must lie between tile_size_1 and "
                               "tile_size_0 / 2 (9.5-17.5 s on a 1 km ocean); outside that it is not drawn and the "
                               "renderer warns once. Live-tunable.")
                .def_readwrite("swell_period", &DisplacedMesh::Params::swellPeriod, "Swell peak period Tp (s).")
                .def_readwrite("swell_theta", &DisplacedMesh::Params::swellTheta,
                               "Direction the swell travels toward (radians, 0 = +X).")
                .def_readwrite("swell_spread", &DisplacedMesh::Params::swellSpread,
                               "Swell spreading s of cos^(2s)(theta/2): ~25 nearby storm, ~75 far away; below 1 is taken as 1.")
                .def_readwrite("wave_scale", &DisplacedMesh::Params::waveScale, "Global wave-height multiplier; 1.0 = physical.")
                .def_readwrite("choppiness", &DisplacedMesh::Params::choppiness,
                               "Horizontal pull of the historical chop, read only with cwm off (the Choppy Wave Model draws "
                               "choppiness 1); ~0.45 realistic, >=0.8 folds crests.")
                .def_readwrite("foam_amount", &DisplacedMesh::Params::foamAmount,
                               "Natural whitecap foam scale, live-tunable (1 = ocean whitewater, 0 = none; "
                               "the wake field's foam unaffected). Ocean auto-derives ~size/300.")
                .def_readwrite("texture_size_0", &DisplacedMesh::Params::textureSize0, "Cascade-0 FFT resolution (power of two).")
                .def_readwrite("texture_size_1", &DisplacedMesh::Params::textureSize1, "Cascade-1 FFT resolution (power of two).")
                .def_readwrite("texture_size_2", &DisplacedMesh::Params::textureSize2, "Cascade-2 FFT resolution (power of two).");

        // Adaptive vertex-density warp (DisplacedMesh::MeshWarp).
        py::class_<DisplacedMesh::MeshWarp>(displaced, "MeshWarp")
                .def_readwrite("center_x", &DisplacedMesh::MeshWarp::centerX)
                .def_readwrite("center_z", &DisplacedMesh::MeshWarp::centerZ)
                .def_readwrite("half_range", &DisplacedMesh::MeshWarp::halfRange, "Half-extent the warp covers; 0 = uniform grid (disabled).")
                .def_readwrite("coef_a", &DisplacedMesh::MeshWarp::coefA, "1 = uniform; lower = denser centre (~0.1 ≈ 10 cm centre / 2.7 m edge).");

        // ---- the vessels' footprints ------------------------------------------
        // Hull exclusion. The footprint is plan-form tapered (fine bow, ~75 %
        // beam at the transom) and fades into the wave field over ~2 m outside
        // the hull edge; inside it the surface sits on the vessel's waterline
        // PLANE, so a hull riding a swell carries her waterline with her.
        py::class_<DisplacedMesh::HullExclusion>(displaced, "HullExclusion")
                .def_readwrite("center_x", &DisplacedMesh::HullExclusion::centerX,
                               "World X of the hull's centre (the exclusion origin).")
                .def_readwrite("center_z", &DisplacedMesh::HullExclusion::centerZ)
                .def_readwrite("half_length", &DisplacedMesh::HullExclusion::halfLength,
                               "Half the vessel's length (m). 0 DISABLES hull exclusion.")
                .def_readwrite("half_beam", &DisplacedMesh::HullExclusion::halfBeam, "Half the beam (m).")
                .def_readwrite("stern_beam", &DisplacedMesh::HullExclusion::sternBeam,
                               "The share of her beam the footprint keeps at her stern (default 0.75; about 0.95 for a "
                               "square transom as wide as she is).")
                .def_readwrite("bow_power", &DisplacedMesh::HullExclusion::bowPower,
                               "How her bow runs out: half_beam (1 - (z / half_length)^2) ^ bow_power (default 0.6, a "
                               "full bow; 1 with stern_beam 0 = the two sharp ends of a longship).")
                .def_readwrite("open", &DisplacedMesh::HullExclusion::open,
                               "An open boat, her inside in sight (default False): the sea comes to her planking as high "
                               "as it stands, and none of it is over her waterline inside.")
                .def_readwrite("freeboard", &DisplacedMesh::HullExclusion::freeboard,
                               "open: how high her rail is over the waterline amidships (m). No crest beside her stands "
                               "higher. 0 (the default) = no limit.")
                .def_readwrite("flare", &DisplacedMesh::HullExclusion::flare,
                               "open: how much wider she is, a side, for each metre over her waterline.")
                .def_readwrite("sin_yaw", &DisplacedMesh::HullExclusion::sinYaw,
                               "sin/cos of the heading: forward = (sin_yaw, cos_yaw), starboard = (cos_yaw, -sin_yaw).")
                .def_readwrite("cos_yaw", &DisplacedMesh::HullExclusion::cosYaw)
                .def_readwrite("center_y", &DisplacedMesh::HullExclusion::centerY,
                               "World Y of the hull's DESIGN WATERLINE at (center_x, center_z) — "
                               "the height the water should meet the hull at, not the deck. "
                               "0 (the default) = the ocean rest plane, i.e. the pre-2026-08 behaviour.")
                .def_readwrite("pitch", &DisplacedMesh::HullExclusion::pitch,
                               "Waterline-plane pitch (rad), POSITIVE = bow up. Clamped to +/-1 rad.")
                .def_readwrite("roll", &DisplacedMesh::HullExclusion::roll,
                               "Waterline-plane roll (rad), POSITIVE = starboard up. Clamped to +/-1 rad.")
                .def("set_pose",
                     [](DisplacedMesh::HullExclusion& h, float x, float z, float y,
                        float yaw, float pitch, float roll, float half_length, float half_beam) {
                         h.centerX = x;
                         h.centerZ = z;
                         h.centerY = y;
                         h.sinYaw = std::sin(yaw);
                         h.cosYaw = std::cos(yaw);
                         h.pitch = pitch;
                         h.roll = roll;
                         if (half_length >= 0.f) h.halfLength = half_length;
                         if (half_beam >= 0.f) h.halfBeam = half_beam;
                     },
                     py::arg("x"), py::arg("z"), py::arg("y") = 0.f,
                     py::arg("yaw") = 0.f, py::arg("pitch") = 0.f, py::arg("roll") = 0.f,
                     py::arg("half_length") = -1.f, py::arg("half_beam") = -1.f,
                     "One-call per-frame update: world XZ, waterline height, heading (rad, 0 = +Z) "
                     "and the two plane angles. half_length/half_beam are left alone when negative, "
                     "so the usual pattern is to set them once and then call set_pose(x, z, y, yaw, "
                     "pitch, roll) every frame.");

        // One of the mesh's vessels: its own hull exclusion, the same member
        // the mesh itself exposes for vessel 0.
        py::class_<VesselRef>(displaced, "Vessel",
                              "One vessel on the ocean (mesh.vessel(i)): its hull exclusion. "
                              "Vessel 0 is the mesh's own hull_exclusion.")
                .def_property_readonly("index", [](const VesselRef& v) { return v.index; })
                .def_property_readonly("hull_exclusion",
                                       [](const VesselRef& v) { return &v.mesh->vesselHull(v.index); },
                                       py::return_value_policy::reference_internal,
                                       "This vessel's footprint + waterline plane; set each frame before "
                                       "render(). half_length = 0 (the default) takes the vessel off the ocean.")
                .def("__repr__", [](const VesselRef& v) {
                    const auto& h = v.mesh->vesselHull(v.index);
                    return "<DisplacedMesh.Vessel " + std::to_string(v.index) +
                           (h.halfLength > 0.f ? " at (" + std::to_string(h.centerX) + ", " +
                                                         std::to_string(h.centerZ) + ")>"
                                               : " (off)>");
                });
        displaced.attr("MAX_VESSELS") = DisplacedMesh::kMaxVessels;

        // ── The wake field: what propellers, jets and paddles leave on the water ──
        py::class_<DisplacedMesh::WakeField>(displaced, "WakeField",
                                             "The ocean's wake field (mesh.wake_field): world-anchored patches of "
                                             "simulated water surface that carry foam, bubbles under the surface, "
                                             "turbulence, the lane of flattened short waves, and the water's own "
                                             "velocity. Fed by mesh.add_wake_source(), placed with "
                                             "mesh.wake_patch(i). Off until resolution > 0.")
                .def_readwrite("resolution", &DisplacedMesh::WakeField::resolution,
                               "Texels a side per patch (64..2048); 0 = off, the default. LATCHED when the "
                               "renderer first sees the mesh: set it before the first render().")
                .def_readwrite("patches", &DisplacedMesh::WakeField::patches,
                               "Patches allocated (1..MAX_WAKE_PATCHES). Latched with resolution.")
                .def_readwrite("foam_life", &DisplacedMesh::WakeField::foamLife,
                               "e-folding time (s) of a thick film of foam.")
                .def_readwrite("foam_thinning", &DisplacedMesh::WakeField::foamThinning,
                               "How many times faster a thin film goes than a thick one (>= 1): foam dies "
                               "from its edges in and breaks up, rather than dimming as a whole.")
                .def_readwrite("aeration_life", &DisplacedMesh::WakeField::aerationLife,
                               "e-folding time (s) of the bubbles under the surface.")
                .def_readwrite("turbulence_life", &DisplacedMesh::WakeField::turbulenceLife,
                               "e-folding time (s) of the turbulence.")
                .def_readwrite("lane_life", &DisplacedMesh::WakeField::laneLife,
                               "How long (s) the lane where the short waves are flattened lasts behind a producer 10 m wide "
                               "(a source of radius 5 m) in a calm; a narrower one's is shorter in proportion, and the "
                               "wind shortens it and makes it shallower (it grows the short waves back), so a rough sea "
                               "keeps no mirror astern.")
                .def_readwrite("velocity_life", &DisplacedMesh::WakeField::velocityLife,
                               "e-folding time (s) of the water's mean flow (a race slowing down).")
                .def_readwrite("eddy_texels", &DisplacedMesh::WakeField::eddyTexels,
                               "Size of the large turbulent eddies, in texels, for a patch that does not "
                               "name its own (WakePatch.eddy).")
                .def_readwrite("spread", &DisplacedMesh::WakeField::spread,
                               "Eddy diffusivity K = spread x turbulence x eddy size (m2/s): how fast the "
                               "lane and the bubbles widen.")
                .def_readwrite("ripple_resolution", &DisplacedMesh::WakeField::rippleResolution,
                               "The patches' RIPPLES, the waves their producers make (a hull's fan, a paddle's "
                               "rings): wavenumbers a side of each patch's small linear sea, a power of two in "
                               "128..1024; 0 = none, the default. Latched with resolution. What forces them is "
                               "a source's `push`.")
                .def_readwrite("ripple_life", &DisplacedMesh::WakeField::rippleLife,
                               "e-folding time (s) of a ripple. A patch's waves are also made to die before "
                               "they have crossed it (1.5 x its fastest pusher's speed / its side, a second), "
                               "because its sea is periodic over its side.")
                .def_readwrite("ripple_viscosity", &DisplacedMesh::WakeField::rippleViscosity,
                               "m2/s: a ripple of wavenumber k also dies at 2 nu k^2, the shortest first.")
                .def_readwrite("ripple_gain", &DisplacedMesh::WakeField::rippleGain,
                               "Scales the slope the water shade reads; 1 = what linear theory gives.")
                .def_readwrite("ripple_heights", &DisplacedMesh::WakeField::rippleHeights,
                               "The ripples' height is part of the ocean's geometry, and an absorbing layer at "
                               "each window's edge takes up the waves that reach it instead of the forced decay. "
                               "On by default (THREEPP_WAKE_HEIGHTS=0 turns it off). Live.")
                .def_readwrite("lace", &DisplacedMesh::WakeField::lace,
                               "The foam level (share of the surface covered) that water full of air carries: "
                               "a race or a boil wears a lace of foam, and its air is drawn in plumes under it. "
                               "0 = the film alone over an even haze. Default 0.5. Read every frame.")
                .def_readwrite("albedo", &DisplacedMesh::WakeField::albedo,
                               "Scales the light the film and the bubbles turn back; 1 = as the water shade "
                               "has them (the default). Read every frame. A scene whose camera opens wide at "
                               "night turns it down: under a moon, or the night sky's own light, a race is "
                               "otherwise a pale band on a sea that mirrors a dark sky.");

        py::class_<DisplacedMesh::WakePatch>(displaced, "WakePatch",
                                             "One patch of the wake field (mesh.wake_patch(i)): a square of water, "
                                             "`size` m a side at the field's resolution, centred where you put it. "
                                             "World-anchored: move the centre every frame (it snaps to whole texels) "
                                             "and what was deposited stays where it was; what the patch leaves "
                                             "behind is dropped. size = 0 turns the patch off and empties it.")
                .def_readwrite("center_x", &DisplacedMesh::WakePatch::centerX)
                .def_readwrite("center_z", &DisplacedMesh::WakePatch::centerZ)
                .def_readwrite("size", &DisplacedMesh::WakePatch::size, "Side (m). 0 = off.")
                .def_readwrite("eddy", &DisplacedMesh::WakePatch::eddy,
                               "Size (m) of the large eddies of this patch's turbulent flow: about the width "
                               "of what stirs it. 0 = wake_field.eddy_texels texels.")
                .def("set", [](DisplacedMesh::WakePatch& p, float x, float z, float size) {
                         p.centerX = x;
                         p.centerZ = z;
                         p.size    = size;
                     },
                     py::arg("center_x"), py::arg("center_z"), py::arg("size"))
                .def_readwrite("ripple_size", &DisplacedMesh::WakePatch::rippleSize,
                               "Side (m) of the window its RIPPLES are shown through, which is also the "
                               "period of its small sea: the smaller, the finer its waves are drawn and the "
                               "sooner they have to die. 0 = the patch's own window.")
                .def_readwrite("ripple_center_x", &DisplacedMesh::WakePatch::rippleCenterX)
                .def_readwrite("ripple_center_z", &DisplacedMesh::WakePatch::rippleCenterZ)
                .def("set_ripples", [](DisplacedMesh::WakePatch& p, float x, float z, float size) {
                         p.rippleCenterX = x;
                         p.rippleCenterZ = z;
                         p.rippleSize    = size;
                     },
                     py::arg("center_x"), py::arg("center_z"), py::arg("size"),
                     "Give its ripples their own window (move the centre every frame; a new size "
                     "starts them from still water).")
                .def("__repr__", [](const DisplacedMesh::WakePatch& p) {
                    return p.size > 0.f ? "<DisplacedMesh.WakePatch " + std::to_string(p.size) + " m at (" +
                                                  std::to_string(p.centerX) + ", " + std::to_string(p.centerZ) + ")>"
                                        : std::string("<DisplacedMesh.WakePatch (off)>");
                });
        displaced.attr("MAX_WAKE_PATCHES") = DisplacedMesh::kMaxWakePatches;
        displaced.attr("MAX_WAKE_SOURCES") = DisplacedMesh::kMaxWakeSources;

        displaced
                .def(py::init([](std::shared_ptr<BufferGeometry> g, const py::object& mat) {
                         return std::make_shared<DisplacedMesh>(std::move(g), as_material(mat));
                     }),
                     py::arg("geometry"), py::arg("material"),
                     "Low-level constructor. Most callers want Ocean instead, which builds the "
                     "plane + water material + cascade defaults for you.")
                // Mutable sub-objects — `mesh.params.wind_speed = 8` writes through.
                .def_property_readonly("params", [](DisplacedMesh& o) { return &o.params; },
                                       py::return_value_policy::reference_internal)
                .def_property_readonly("warp", [](DisplacedMesh& o) { return &o.warp; },
                                       py::return_value_policy::reference_internal)
                .def_readwrite("rt_proxy_cells", &DisplacedMesh::rtProxyCells,
                               "The surface the rays see: the acceleration structure is built over every s-th "
                               "grid line, s chosen so the traced grid has at most this many cells a side (the "
                               "raster draws the full grid). 0 = trace the full grid. Read when the renderer "
                               "first sees the mesh. tp.Ocean does not read it: its patch mesh traces a fixed "
                               "set of triangles.")
                .def_property_readonly("hull_exclusion", [](DisplacedMesh& o) { return &o.hullExclusion; },
                                       py::return_value_policy::reference_internal,
                                       "Vessel 0's footprint + waterline plane; set each frame before "
                                       "render(). half_length = 0 (the default) disables it. "
                                       "More vessels: vessel(i).")
                .def("vessel",
                     [](const std::shared_ptr<DisplacedMesh>& o, uint32_t index) {
                         if (index >= DisplacedMesh::kMaxVessels)
                             throw py::index_error("vessel index " + std::to_string(index) + " out of range (MAX_VESSELS = " +
                                                   std::to_string(DisplacedMesh::kMaxVessels) + ")");
                         return VesselRef{o, index};
                     },
                     py::arg("index"),
                     "Vessel `index` (0..MAX_VESSELS-1) on this ocean: its own hull_exclusion. Vessel 0 "
                     "is the mesh's own hull_exclusion. A vessel takes part while its half_length > 0.")
                // The wake field. Sources last one frame: clear and repopulate
                // before render().
                .def_property_readonly("wake_field", [](DisplacedMesh& o) { return &o.wakeField; },
                                       py::return_value_policy::reference_internal,
                                       "The wake field's switch and knobs (DisplacedMesh.WakeField).")
                .def("wake_patch",
                     [](DisplacedMesh& o, uint32_t index) -> DisplacedMesh::WakePatch& {
                         if (index >= DisplacedMesh::kMaxWakePatches) throw py::index_error("wake patch index out of range");
                         return o.wakePatches[index];
                     },
                     py::arg("index"), py::return_value_policy::reference_internal,
                     "Patch `index` (0..MAX_WAKE_PATCHES-1) of the wake field.")
                .def("clear_wake_sources", &DisplacedMesh::clearWakeSources)
                .def("add_wake_source",
                     [](DisplacedMesh& o, float x, float z, float vx, float vz, float radius, float foam,
                        float aeration, float turbulence, float lane, const py::object& xPrev, const py::object& zPrev,
                        float push, float ax, float az, int patch, float taper, float draft, float flux) {
                         DisplacedMesh::WakeSource s{};
                         s.x1 = x;
                         s.z1 = z;
                         s.x0 = xPrev.is_none() ? x : xPrev.cast<float>();
                         s.z0 = zPrev.is_none() ? z : zPrev.cast<float>();
                         s.vx = vx;
                         s.vz = vz;
                         s.radius     = radius;
                         s.foam       = foam;
                         s.aeration   = aeration;
                         s.turbulence = turbulence;
                         s.lane       = lane;
                         s.push       = push;
                         s.ax         = ax;
                         s.az         = az;
                         s.patch      = patch;
                         s.taper      = taper;
                         s.draft      = draft;
                         s.flux       = flux;
                         o.addWakeSource(s);
                     },
                     py::arg("x"), py::arg("z"), py::arg("vx") = 0.0f, py::arg("vz") = 0.0f, py::arg("radius") = 0.3f,
                     py::arg("foam") = 0.0f, py::arg("aeration") = 0.0f, py::arg("turbulence") = 0.0f,
                     py::arg("lane") = 0.0f, py::arg("x_prev") = py::none(), py::arg("z_prev") = py::none(),
                     py::arg("push") = 0.0f, py::arg("ax") = 0.0f, py::arg("az") = 0.0f, py::arg("patch") = -1,
                     py::arg("taper") = 0.0f, py::arg("draft") = 0.0f, py::arg("flux") = 0.0f,
                     "One producer's mark for this frame: a gaussian of `radius` m on the surface, swept from "
                     "(x_prev, z_prev), where the producer was at the last frame, to (x, z), so a coarse time "
                     "step leaves no gaps. (vx, vz) is the water velocity it imparts, over the ground (a "
                     "propeller's race runs astern at its speed THROUGH the water). foam and aeration are 0..1, "
                     "turbulence is an rms speed in m/s, lane 0..1 is how far the short waves are flattened. "
                     "It lands in every patch that covers it. More than MAX_WAKE_SOURCES a frame are dropped.\n\n"
                     "`push` is what forces the RIPPLES (wake_field.ripple_resolution): the force in N the "
                     "producer bears down on the water with, a gaussian of `radius` drawn out to a line that "
                     "reaches (ax, az) to either side of (x, z). A floating hull pushes with its weight along "
                     "its length; where it moves, the waves that keep up with it are the ones that grow, "
                     "which is its wake. `patch` is the patch whose ripples it forces (-1 = the first that "
                     "holds it); a source with a push and nothing else leaves only waves. `taper` rounds the line's "
                     "ends (a trapezoid, the line convolved with one of taper x its half length). `draft` (m) is "
                     "how deep the load is carried: the push spread over 0..draft, which weakens its waves of "
                     "wavenumber k by (1 - e^(-k draft)) / (k draft), as a hull's are (0 = a load on the surface).\n\n"
                     "`flux` is the ripples' other forcing, a hull's THICKNESS: the volume (m3/s) the source puts "
                     "into the water (negative: a sink), spread like a push (radius, ax/az, taper, draft). A "
                     "stretch of hull whose sectional area falls by dA toward the way she goes is a source of "
                     "-U dA at her surge U (thin-ship theory). Moving from (x_prev, z_prev) to (x, z) it presses "
                     "on the sea with its double-body flow's pressure; unlike a push it leaves no still dent, so "
                     "the water it raises at a bow is shown with its waves.")
                // CPU mirror of the GPU wave height — for buoyancy / placing floats.
                // Valid after a Vulkan render() has filled the height fields.
                .def("sample_height", &DisplacedMesh::sampleHeight,
                     py::arg("world_x"), py::arg("world_z"), py::arg("cascade_mask") = 0b111u,
                     "Combined wave height (m) at a world XZ. cascade_mask selects cascades "
                     "(bit i = cascade i). Returns 0 until a Vulkan render() has run.")
                .def(
                        "sample_heights",
                        [](const DisplacedMesh& o, py::array_t<float, py::array::c_style | py::array::forcecast> x,
                           py::array_t<float, py::array::c_style | py::array::forcecast> z, uint32_t cascadeMask) {
                            if (x.ndim() != 1 || z.ndim() != 1 || x.shape(0) != z.shape(0))
                                throw py::value_error("sample_heights: world_x and world_z must be 1-D arrays of one length");
                            const auto n = static_cast<size_t>(x.shape(0));
                            py::array_t<float> out(static_cast<py::ssize_t>(n));
                            o.sampleHeights(x.data(), z.data(), out.mutable_data(), n, cascadeMask);
                            return out;
                        },
                        py::arg("world_x"), py::arg("world_z"), py::arg("cascade_mask") = 0b111u,
                        "sample_height at many points in one call: world_x and world_z are 1-D arrays of one length, "
                        "and the result is a float32 array of the heights (m), each exactly what sample_height returns "
                        "at its point. The points are shared out over threepp's thread pool, so a hull's or a fleet's "
                        "points cost one call instead of one each.")
                .def(
                        "sample_displacements",
                        [](const DisplacedMesh& o, py::array_t<float, py::array::c_style | py::array::forcecast> x,
                           py::array_t<float, py::array::c_style | py::array::forcecast> z, uint32_t cascadeMask) {
                            if (x.ndim() != 1 || z.ndim() != 1 || x.shape(0) != z.shape(0))
                                throw py::value_error("sample_displacements: rest_x and rest_z must be 1-D arrays of one length");
                            const auto n = static_cast<size_t>(x.shape(0));
                            py::array_t<float> out({static_cast<py::ssize_t>(n), py::ssize_t{3}});
                            o.sampleDisplacements(x.data(), z.data(), out.mutable_data(), n, cascadeMask);
                            return out;
                        },
                        py::arg("rest_x"), py::arg("rest_z"), py::arg("cascade_mask") = 0b111u,
                        "Where the waves have carried the water that lies at rest at each point: an N x 3 float32 array "
                        "of (dx, height, dz) in metres, so it is now at (rest_x + dx, height, rest_z + dz). sample_heights "
                        "asks what is at a place; this follows the same water, as the foam on it does. 0 until a Vulkan "
                        "render() has run.")
                .def(
                        "set_wave_climate",
                        [](DisplacedMesh& o, py::array_t<float, py::array::c_style | py::array::forcecast> a,
                           float originX, float originZ, float sizeX, float sizeZ) {
                            if (a.ndim() != 3 || a.shape(2) != 4)
                                throw py::value_error("set_wave_climate: the map must be an H x W x 4 float array");
                            const auto h = static_cast<uint32_t>(a.shape(0));
                            const auto w = static_cast<uint32_t>(a.shape(1));
                            std::vector<float> data(a.data(), a.data() + a.size());
                            o.setWaveClimate(std::move(data), w, h, originX, originZ, sizeX, sizeZ);
                        },
                        py::arg("map"), py::arg("origin_x"), py::arg("origin_z"), py::arg("size_x"), py::arg("size_z"),
                        "The site's wave climate: an H x W x 4 float32 map over the rectangle "
                        "[origin_x, origin_x + size_x] x [origin_z, origin_z + size_z] of the ocean's XZ, "
                        "row j along z, column i along x, read bilinearly between texel centres and clamped "
                        "at its edges. Channels 0, 1, 2 scale cascades 0, 1, 2 (height and horizontal "
                        "displacement, per vertex and per pixel; the crest foam and sample_height follow); "
                        "channel 3 is not read. 1 everywhere is the sea without a map. Set it before the first "
                        "render for the crest foam to follow it.")
                .def(
                        "set_external_cascade",
                        [](DisplacedMesh& o, uint32_t cascade,
                           py::array_t<float, py::array::c_style | py::array::forcecast> height,
                           py::object disp) {
                            if (cascade > 2u) throw py::value_error("set_external_cascade: cascade is 0, 1 or 2");
                            const float tile = cascade == 0u ? o.params.tileSize0 : cascade == 1u ? o.params.tileSize1 : o.params.tileSize2;
                            const uint32_t size = cascade == 0u ? o.params.textureSize0 : cascade == 1u ? o.params.textureSize1 : o.params.textureSize2;
                            if (tile <= 0.f) throw py::value_error("set_external_cascade: this ocean has no such cascade");
                            if (height.ndim() != 2 || height.shape(0) != height.shape(1) || static_cast<uint32_t>(height.shape(0)) != size)
                                throw py::value_error("set_external_cascade: height must be an N x N float array, N the cascade's texture size (" + std::to_string(size) + ")");
                            const size_t texels = size_t(size) * size;
                            auto& e = o.externalCascades[cascade];
                            e.height.assign(texels * 2, 0.f);
                            e.disp.assign(texels * 2, 0.f);
                            const float* h = height.data();
                            for (size_t q = 0; q < texels; ++q) e.height[2 * q] = h[q] * tile;
                            if (!disp.is_none()) {
                                auto d = disp.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                                if (d.ndim() != 3 || static_cast<uint32_t>(d.shape(0)) != size || static_cast<uint32_t>(d.shape(1)) != size || d.shape(2) != 2)
                                    throw py::value_error("set_external_cascade: disp must be an N x N x 2 float array");
                                const float* dp = d.data();
                                for (size_t q = 0; q < texels * 2; ++q) e.disp[q] = dp[q] * tile;
                            }
                            e.dim = size;
                        },
                        py::arg("cascade"), py::arg("height"), py::arg("disp") = py::none(),
                        "Supply cascade 0, 1 or 2 yourself instead of its spectrum and inverse FFT: `height` is an "
                        "N x N float32 array in metres (N = the cascade's texture size), row j along z, column i along "
                        "x, the centre of texel (i, j) over the ocean's XZ at (i + 0.5, j + 0.5) * tile_size / N, periodic over the tile "
                        "(cascade 1 in its rotated domain); `disp` is the horizontal displacement, N x N x 2 (x, z) "
                        "in metres, or None for none. The drawn sea is the height times wave_scale and the "
                        "displacement times the choppiness, as for the built-in waves, but with no bound harmonic "
                        "(bound_waves) and no crest sharpening of its own, since both read the wavenumber of the "
                        "spectrum it replaces; displacement, normals, crest "
                        "foam, the traced surface and sample_height all follow the supplied field. The field is "
                        "uploaded every frame as it stands, so call this again for each new instant.")
                .def(
                        "clear_external_cascade",
                        [](DisplacedMesh& o, uint32_t cascade) {
                            if (cascade > 2u) throw py::value_error("clear_external_cascade: cascade is 0, 1 or 2");
                            o.externalCascades[cascade] = {};
                        },
                        py::arg("cascade"), "Give the cascade back to its spectrum and inverse FFT.")
                .def("clear_wave_climate", &DisplacedMesh::clearWaveClimate,
                     "Drop the wave climate map: one sea everywhere again.")
                .def_property_readonly("has_wave_climate", &DisplacedMesh::hasWaveClimate)
                .def(
                        "wave_climate_gain",
                        [](const DisplacedMesh& o, float x, float z) {
                            const auto g = o.waveClimateGain(x, z);
                            return py::make_tuple(g[0], g[1], g[2]);
                        },
                        py::arg("x"), py::arg("z"),
                        "The wave climate's three cascade gains at a rest point (1, 1, 1 without a map).")
                .def(
                        "shore_gain",
                        [](const DisplacedMesh& o, float x, float z) {
                            const auto g = o.shoreGain(x, z);
                            return py::make_tuple(g[0], g[1], g[2]);
                        },
                        py::arg("x"), py::arg("z"),
                        "The three cascade gains over the shore's depth at a rest point (Vulkan; read back under "
                        "sample_height's opt-in, so 1, 1, 1 until sample_height has been called and a frame or two "
                        "rendered): each cascade shoaled a little and held under the breaking limit over shallow "
                        "water, the two long ones also spread or gathered by their turn over the bed (lower in a "
                        "lee, higher on a point), as the drawn sea and sample_height scale them.")
                .def(
                        "shore_bend",
                        [](const DisplacedMesh& o, float x, float z) {
                            const auto b = o.shoreBend(x, z);
                            return py::make_tuple(b.d[0], b.d[1], b.d[2], b.d[3], b.amp[0], b.amp[1],
                                                  b.turn[0], b.turn[1], b.turn[2], b.turn[3],
                                                  b.d2[0], b.d2[1], b.amp[2], b.turn2[0], b.turn2[1]);
                        },
                        py::arg("x"), py::arg("z"),
                        "The two long cascades' turn over the bed at a rest point, under shore_gain's opt-in: "
                        "(dx0, dz0, dx1, dz1, amp0, amp1, cos0, sin0, cos1, sin1, dx2, dz2, amp2, cos2, sin2). "
                        "Cascade c is read at (x + dxc, z + dzc), where the waves that reach (x, z) came from (its "
                        "crests turned toward the shore and shortened over the bed), its displacement turned by "
                        "(cosc, sinc); ampc is its refraction factor. Cascade 2, the chop, is bent near the camera "
                        "only (the shore's near window). (0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0) in the open "
                        "sea.")
                .def(
                        "shore_depth",
                        [](const DisplacedMesh& o, float x, float z) { return o.shoreDepthAt(x, z); },
                        py::arg("x"), py::arg("z"),
                        "The water's depth under the rest level over the shore's windows (m; 0 on land, -1 "
                        "outside them), under shore_gain's opt-in.");

        // ---- Ocean -----------------------------------------------------------
        // The one-liner: builds the patch mesh, the tuned transmissive water
        // material, and a sensible 3-cascade spectrum.
        py::class_<Ocean, DisplacedMesh, std::shared_ptr<Ocean>>(m, "Ocean")
                .def(py::init([](float size, unsigned int resolution, float wind_speed, float wind_theta,
                                 float choppiness, float wave_scale, float tile_size_1, float tile_size_2,
                                 unsigned int fft_size, float size_z, unsigned int resolution_z,
                                 const std::string& look, float fetch, bool horizon) {
                         Ocean::Options o;
                         o.horizon = horizon;
                         o.size = size;
                         o.sizeZ = size_z;
                         o.resolution = resolution;
                         o.resolutionZ = resolution_z;
                         o.windSpeed = wind_speed;
                         o.windTheta = wind_theta;
                         o.fetch = fetch;
                         o.choppiness = choppiness;
                         o.waveScale = wave_scale;
                         o.tileSize1 = tile_size_1;
                         o.tileSize2 = tile_size_2;
                         o.fftSize = fft_size;
                         if (look == "ocean") o.look = Ocean::Look::Ocean;
                         else if (look == "pond") o.look = Ocean::Look::Pond;
                         else if (look == "fjord") o.look = Ocean::Look::Fjord;
                         else if (look != "auto")
                             throw py::value_error("look must be 'auto', 'ocean', 'pond' or 'fjord'");
                         return Ocean::create(o);
                     }),
                     py::arg("size") = 1000.0f, py::arg("resolution") = 512u,
                     py::arg("wind_speed") = 10.0f, py::arg("wind_theta") = 0.6f,
                     py::arg("choppiness") = 0.55f, py::arg("wave_scale") = 1.0f,
                     py::arg("tile_size_1") = -1.0f, py::arg("tile_size_2") = -1.0f,
                     py::arg("fft_size") = 1024u,
                     py::arg("size_z") = 0.0f, py::arg("resolution_z") = 0u,
                     py::arg("look") = "auto", py::arg("fetch") = 0.0f, py::arg("horizon") = false,
                     "A ready-to-use FFT ocean. Add it to a Scene and render with the Vulkan "
                     "renderer. size is the local-X extent (m); size_z=0 makes a square, >0 a "
                     "rectangle (the wave field is unaffected). horizon=True is the open sea: no "
                     "edge, the water reaches the horizon (size then sets only the wave scale). The "
                     "mesh is a quadtree of patches round the camera, fine near it and coarser with "
                     "distance; resolution and resolution_z are not read. "
                     "fft_size caps the per-cascade FFT resolutions (band-passed cascades auto-size "
                     "below it). tile_size_1/2 default to -1 = auto: scaled from the larger extent "
                     "(a 1000 m ocean gets the classic 127/9.3 bands, a 16 m pond gets dm-scale "
                     "ripples); 0 disables a cascade, >0 pins it. Ponds also want wind_speed 2-5. "
                     "look picks the water material: 'auto' = pond recipe under 100 m, ocean above; "
                     "'ocean'/'pond' pin it regardless of scale; 'fjord' is the glacial recipe whose turquoise "
                     "comes from volume SCATTERING (Vulkan deferred only). fetch (m) = 0 is a fully developed sea "
                     "(long swell); 20e3-40e3 gives the shorter, steeper JONSWAP chop of a coastal sea "
                     "(see Params.fetch). wind_theta is the direction the wind blows TOWARD (radians, "
                     "(cos, sin) in world XZ, 0 = toward +X).")
                .def("warp_toward", &Ocean::warpToward,
                     py::arg("world_x"), py::arg("world_z"), py::arg("coef_a") = 0.1f,
                     "Pack vertex density toward a world-space focus point (e.g. the camera). "
                     "Call each frame before render().")
                .def("set_wind", &Ocean::setWind, py::arg("speed"), py::arg("theta"),
                     "Set wind speed (m/s) and direction (radians). Live: the renderer "
                     "regenerates the spectra next frame and the sea morphs smoothly into "
                     "the new state.")
                .def("set_weather", &Ocean::setWeather, py::arg("weather"),
                     "Take the wind speed and direction, fetch and swell of a Weather. Live like "
                     "set_wind; call it again after changing the weather (the ocean keeps no "
                     "reference to it).");

        // ---- VesselWash ------------------------------------------------------
        // What a vessel leaves on the wake field, for a boat that is not a
        // usv_rig.StripHull (that module's Wash is the same model). Points and
        // vectors are (x, y, z) in world space.
        using marine::VesselWash;
        using Vec3 = std::array<float, 3>;
        using PropulsorTuple = std::tuple<std::string, Vec3, Vec3, float, bool>;
        const auto v3 = [](const Vec3& a) { return Vector3(a[0], a[1], a[2]); };
        py::class_<VesselWash>(m, "VesselWash",
                               "What a vessel leaves ON the water behind her: one patch of an ocean's wake field "
                               "(ocean.wake_field, on before the first render) and her sources in it. Her "
                               "propulsors' races, the lane her hulls drag, and, where the field has ripples, the "
                               "waves her weight makes. The same model as Wash in examples/rigs/usv_rig.py. "
                               "Clear the ocean's sources once a frame "
                               "(ocean.clear_wake_sources()), then update() every vessel's wash.")
                .def(py::init([](DisplacedMesh& ocean, uint32_t patch, float length, float half_length,
                                 float half_beam, float mass, float centre, float hull_offset, float draft,
                                 const std::vector<std::array<float, 5>>& strips, float size, float ripple_size,
                                 const std::string& waves, const std::vector<std::array<float, 4>>& sections,
                                 float prismatic) {
                         if (patch >= DisplacedMesh::kMaxWakePatches) throw py::index_error("wake patch index out of range");
                         VesselWash::Hull h;
                         h.length     = length;
                         h.halfLength = half_length;
                         h.halfBeam   = half_beam;
                         h.mass       = mass;
                         h.centre     = centre;
                         h.hullOffset = hull_offset;
                         h.draft      = draft;
                         h.prismatic  = prismatic;
                         for (const auto& s : strips) h.strips.push_back({s[0], s[1], s[2], s[3], s[4]});
                         for (const auto& s : sections) h.sections.push_back({s[0], s[1], s[2], s[3]});
                         if (waves == "strips") h.waves = VesselWash::Waves::Strips;
                         else if (waves == "line") h.waves = VesselWash::Waves::Line;
                         else if (waves == "thickness") h.waves = VesselWash::Waves::Thickness;
                         else throw py::value_error("waves is 'strips', 'line' or 'thickness'");
                         return std::make_unique<VesselWash>(ocean, patch, std::move(h), size, ripple_size);
                     }),
                     py::arg("ocean"), py::arg("patch"), py::kw_only(), py::arg("length"), py::arg("half_length"),
                     py::arg("half_beam"), py::arg("mass"), py::arg("centre") = 0.0f, py::arg("hull_offset") = 0.0f,
                     py::arg("draft") = 0.0f, py::arg("strips") = std::vector<std::array<float, 5>>{},
                     py::arg("size") = 0.0f,
                     py::arg("ripple_size") = 0.0f, py::arg("waves") = std::string("strips"),
                     py::arg("sections") = std::vector<std::array<float, 4>>{}, py::arg("prismatic") = 0.6f,
                     py::keep_alive<1, 2>(),
                     "`patch` is the patch of the ocean's wake field that is hers. length: overall (m). "
                     "half_length, half_beam, centre: her footprint at the water and how far ahead of her "
                     "origin its centre lies. hull_offset: a catamaran's hulls lie this far to either side "
                     "(0 = one hull). mass (kg) is what makes her waves. strips: her weight along her hulls "
                     "as (x ahead, z to starboard, share, radius, half length); empty = laid out from the "
                     "footprint, as a load that reaches `draft` m down (0 = resting on the surface: a deep "
                     "hull then throws short steep waves no ship makes). size: her patch's side (0 = 20 lengths, 30..120 m). ripple_size: the window "
                     "her waves are kept in (0 = 10 lengths, at least 16 m).\n\n"
                     "waves: how her hull makes her waves. 'strips' (the default) and 'line' bear down with "
                     "her weight; 'thickness' pushes the water aside with her shape, a displacement ship's "
                     "(thin-ship theory): her sectional area curve, cut into stretches of equal area change, "
                     "each a source of -U dA m3/s at her surge U, so the water stands up at her bow, sinks "
                     "along her shoulders and rises at her stern. sections: that curve as (x ahead, the "
                     "immersed area of her whole section m2, her draft there, her half-breadth at the water), "
                     "stern to bow; empty = a trapezoid of `prismatic` (C_p) over her footprint, 0.97 of "
                     "2 half_beam x draft amidships.")
                .def_property_readonly(
                        "segments",
                        [](const VesselWash& w) {
                            py::list out;
                            for (const auto& g : w.segments()) {
                                out.append(py::make_tuple(g.x, g.dA, g.halfLength, g.radius, g.draft));
                            }
                            return out;
                        },
                        "waves='thickness': her stretches as (x ahead, dA m2 gained toward her bow, half length, "
                        "spread across, draft), stern to bow.")
                .def_readwrite("bow_foam", &VesselWash::bowFoam,
                               "waves='thickness': her bow wave breaking (default True). Its height from Noblesse et al. "
                               "(J. Fluid Mech. 600, 2008): unsteady at U^2/2g below the regime boundary 4.4 tan a / cos a "
                               "= 1 + F, an overturning sheet above it; its broken water lands at sqrt(2 g Z_b) and takes air "
                               "down as a plunging jet does. Laid along her entry, moving out with her first divergent crest.")
                .def_property_readonly(
                        "bow",
                        [](const VesselWash& w) {
                            const auto& b = w.bow();
                            py::dict d;
                            d["froude"]   = b.froude;
                            d["height"]   = b.height;
                            d["unsteady"] = b.unsteady;
                            d["landing"]  = b.landing;
                            d["breaking"] = b.breaking;
                            return d;
                        },
                        "waves='thickness': her bow wave at the last update: froude (on her bow's draft), height (m), "
                        "unsteady (else overturning), landing (m/s, the speed its broken water meets the sea at), "
                        "breaking (0..1, as drawn).")
                .def_readwrite("air", &VesselWash::air, "Scales the air her propulsors take down (1 = as computed).")
                .def_readwrite("lanes", &VesselWash::lanes,
                               "The lane of turbulent water each hull drags astern, smooth among the chop (default True).")
                .def_readwrite("height_mask", &VesselWash::heightMask,
                               "The ocean cascades a propulsor's depth is read against (default 0b011).")
                .def_property_readonly("size", &VesselWash::size)
                .def_property_readonly("ripple_size", &VesselWash::rippleSize)
                .def("update",
                     [v3](VesselWash& w, float dt, const Vec3& origin, const Vec3& forward, const Vec3& velocity,
                          const std::vector<PropulsorTuple>& propulsors) {
                         std::vector<VesselWash::Propulsor> ps;
                         ps.reserve(propulsors.size());
                         for (const auto& [name, at, force, radius, jet] : propulsors) {
                             ps.push_back({name, v3(at), v3(force), radius, jet});
                         }
                         w.update(dt, v3(origin), v3(forward), v3(velocity), ps);
                     },
                     py::arg("dt"), py::arg("origin"), py::arg("forward"), py::arg("velocity"),
                     py::arg("propulsors") = std::vector<PropulsorTuple>{},
                     "After the vessel has moved: place her patch and add this frame's sources. origin: her "
                     "origin at the water; forward: her bow's way; velocity: hers over the ground (m/s). "
                     "propulsors: (name, position of its disc or nozzle, the force it puts on her in N, its "
                     "radius, is it a jet) for each one at work.")
                .def("put",
                     [v3](VesselWash& w, const std::string& name, const Vec3& at, const Vec3& velocity, float radius,
                          float foam, float aeration, float turbulence, float lane, float push) {
                         w.put(name, v3(at), v3(velocity), radius, foam, aeration, turbulence, lane, push);
                     },
                     py::arg("name"), py::arg("at"), py::arg("velocity"), py::arg("radius"), py::arg("foam") = 0.0f,
                     py::arg("aeration") = 0.0f, py::arg("turbulence") = 0.0f, py::arg("lane") = 0.0f,
                     py::arg("push") = 0.0f,
                     "A source of any other producer of hers (a paddle's blade): after update(), every frame "
                     "it is at work.")
                .def("clear", &VesselWash::clear,
                     "Empty her patch and forget where her producers were (after she is placed elsewhere).")
                .def_property_readonly(
                        "report",
                        [](const VesselWash& w) {
                            py::dict out;
                            for (const auto& [name, r] : w.report()) {
                                py::dict d;
                                d["thrust"]     = r.thrust;
                                d["race"]       = r.race;
                                d["at_surface"] = r.atSurface;
                                d["run"]        = r.run;
                                d["froude"]     = r.froude;
                                d["aeration"]   = r.aeration;
                                d["foam"]       = r.foam;
                                out[py::str(name)] = d;
                            }
                            return out;
                        },
                        "Each propulsor's figures at the last update.")
                .def_static("race", &VesselWash::race, py::arg("thrust"), py::arg("advance"), py::arg("area"),
                            py::arg("jet") = false, py::arg("rho") = 1025.0f,
                            "The speed of a propulsor's race through the water (m/s), from momentum theory.");
    }

}// namespace threepp_py

#else// THREEPP_PY_HAS_VULKAN not defined — GL-only build

namespace threepp_py {

    // The FFT ocean needs the Vulkan backend; tp.Ocean / tp.DisplacedMesh are
    // absent on a GL-only build (mirrors init_vulkan's no-op fallback). The
    // weather is renderer-free and stays.
    void init_ocean(py::module_& m) { bindWeather(m); }

}// namespace threepp_py

#endif
