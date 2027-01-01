# threepp

[![Build](https://github.com/markaren/threepp/actions/workflows/config.yml/badge.svg)](https://github.com/markaren/threepp/actions/workflows/config.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Conan Center](https://img.shields.io/conan/v/threepp)](https://conan.io/center/recipes/threepp)
[![PyPI](https://img.shields.io/pypi/v/threepp)](https://pypi.org/project/threepp/)

A cross-platform C++20 3D library with the high-level API of [three.js](https://github.com/mrdoob/three.js/),
and two backends behind one scene graph: portable OpenGL, and a deferred Vulkan renderer with
ray-traced shadows, reflections, AO and GI.

On top of that: a scene editor, PhysX robot simulation, simulated sensors with ground-truth labels
for synthetic data, and Python bindings on PyPI.

![A reach truck in a warehouse aisle with sun through the roof](doc/screenshots/warehouse_aisle.jpg)<br>
*A procedurally generated warehouse in the Vulkan renderer, with sunlight coming through the skylights. The racks, goods,
labels and reach truck are all generated in code. The [reach_truck](examples/extras/vehicle/reach_truck.cpp) example has
the truck working in a warehouse like this one.*

**New here?** [Getting started](doc/getting_started.md) walks through the concepts the library is
built from: the scene graph, ownership and lifetimes, geometry and materials, lights, the frame
loop, loaders and the two backends. The [examples](examples) folder is the de-facto reference.

## Features

**three.js parity.** The API follows three.js [r129](https://github.com/mrdoob/three.js/tree/r129),
with selected features from r186 on the OpenGL path (shadow filtering, environment and background
controls, material fixes, the newer post-processing passes).

* Mesh, InstancedMesh, Line, Points, Sprites, 2D/3D text (typeface.json and TTF)
* The usual geometries, lights (including RectArea), cameras, raycasting, animation, morph targets and bones
* Physical materials with transmission, alpha hash and alpha-to-coverage; PMREM environment maps and `RoomEnvironment`
* Shadows, Water and Sky shaders, and Orbit, Trackball, Fly, Drag and Transform controls
* `EffectComposer` with bloom, depth of field, GTAO, outline, FXAA and output passes
* Loaders: glTF/GLB (with meshopt), OBJ/MTL, STL, COLLADA, SVG, URDF/xacro (no ROS needed), PNG/JPEG, DDS, WebP, HDR and EXR; opt-in USD
* Scene serialization as three.js Object JSON or a single-file `.tpz` archive; three.js editor documents load as-is

**Rendering beyond three.js**

* A deferred Vulkan renderer: raster G-buffer, ray-traced shadows (or cascaded shadow maps), reflections,
  AO and probe GI, volumetric fog, denoising and TAA, DLSS and FSR 3.1 upscaling,
  GPU occlusion culling, and a path tracer for reference stills of the same scene
* `Ocean` (Vulkan): three-cascade FFT water with foam, wind, JONSWAP fetch and an underwater view
* `ParticleField`: GPU particles for fire, smoke, snow, rain and granular material coupled to physics, rendered as
  meshes, billboards or volumetric media (OpenGL supports billboards from emitters, and volumetric
  rendering of CPU-driven fields such as `FireEffect`)
* Gaussian splatting: `SplatCloud` renders `.ply` and SOG scans on both backends, and a scan can be
  converted to a triangle mesh for physics and sensors ([doc/vulkan_splats.md](doc/vulkan_splats.md))
* Virtualized geometry (Vulkan): static meshes with tens of thousands of triangles or more are split into
  clusters with a hierarchy of LODs. GPU culling selects the visible clusters at roughly one pixel of error, so the
  triangle count depends on the screen resolution rather than on the scene
  ([doc/vulkan_virtualized_geometry.md](doc/vulkan_virtualized_geometry.md))

**Simulation and perception**

* Ground-truth labels: stable instance ids and semantic classes per pixel on both backends
  (`readLabels`), with the same lens distortion as the image, plus metric depth, normals and motion from
  the G-buffer (Vulkan). `addView` renders several cameras from a single scene build
* Simulated sensors: lidar (VLP-16, HDL-32E, OS1-64, OS0-128 patterns), imaging sonar and marine
  radar (both Vulkan), depth, colour and event cameras, IMU, joint encoders, contact and
  force/torque. Noise is seeded and data is stamped with simulation time: drive `setSimTime` from the
  same clock and frames are reproduced bit for bit
* A physical camera model: exposure from aperture, shutter and ISO, OpenCV intrinsics, lens distortion
  applied to both image and labels, and sensor noise
* PhysX: rigid bodies, articulations built from URDF/xacro with PD drives, tendons and cables, soft
  bodies, GPU particles, vehicles, character controllers and V-HACD convex decomposition, plus a
  damped-least-squares IK solver
* Cloth simulation on the CPU, for flags, sails and curtains (`ClothMesh`) and for clothing on animated
  characters (`Garment`)
* Strand-based hair (`Hair`): up to a few hundred thousand strands attached to a character's skeleton, simulated in a
  compute pass, with fewer strands drawn at a distance
* Flowing water (`River`): streams, rapids, waterfalls and sluices over arbitrary terrain, using a shallow-water
  solver on the GPU on both backends
* Deformable terrain in Python with NVIDIA Warp: Bekker-Wong mud and snow, and MLS-MPM granular soil
  that supports a wheel, compared with terramechanics data
* Zero-copy CUDA interop: NVIDIA Warp and other CUDA code can write directly to vertex buffers,
  and rendered frames are available as CUDA tensors

![Spot in a warehouse, shown as a rendered image, depth, labels and surface normals](doc/screenshots/robot_labels.jpg)<br>
*Spot walking through a generated warehouse: rendered image, depth, labels and surface normals, each from a different
moment of the walk (scene not in the repository; robot model by Boston Dynamics)*

**Content and tooling**

* Character modelling in code: sculpt with signed distance functions (`sdf::`), turn the result into a closed mesh
  (`sdf::mesh`), simplify it (`thinGeometry`), UV-unwrap it (`unwrap`), bake normal and colour maps (`Bake`) and compute
  skin weights for a skeleton (`skinWeights`). It works from both C++ and Python, and
  [salamander.py](python/examples/salamander.py) shows every step in a single file
* Procedural animals, most of them built this way: red deer, white-tailed eagle, herring gull, dipper, squirrel,
  butterflies, cod, saithe and mackerel
* Procedural terrain, rocks, trees, wild plants, grass, fences, conveyors, pallet racks, factory halls, ladders and
  bird flocks; real-world terrain built from Norwegian open data (`terrain::GeoScene`)
* Roads, walkways, forest trails, streams and power lines, each defined by a few points on the map (`terrain::Corridors`).
  The terrain is graded to fit and trees in the way are removed. Supports junctions, roundabouts, crossings, road markings,
  signs, guardrails, tunnels, bridges and culverts
* Audio via [miniaudio](https://miniaud.io/docs/manual/index.html), with ray-traced occlusion and reverb (`AcousticScene`)
* [Plotting](doc/plot.md): lines, bars, distributions, fields, spectrograms and lit 3D surfaces. Plots can be saved as
  PNG, SVG or PDF without a GPU, shown live in a window or UI panel, or placed in the 3D scene
* A playable [character](doc/character.md): a built-in android with foot placement that adapts to slopes and stairs,
  ladder climbing, and a controller that does not require a physics engine
* A drivable [buggy](doc/buggy.md): a procedurally modelled 4x4 with working suspension that the character can get into
  and drive, with or without PhysX
* A procedural warehouse (`industrial::Warehouse`) and an autonomous reach truck that finds pallets by their rack
  labels, then picks them up and puts them away in PhysX (`vehicle::ReachTruckPilot`)
* A native [user interface](doc/ui.md): panels, controls, plots and labels styled with CSS, drawn on screen or on
  objects in the scene. The [Dear ImGui](https://github.com/ocornut/imgui) helpers are deprecated
* Builds on Windows, Linux, macOS, MinGW and with Emscripten

![Five stages of modelling a troll, from rough shapes to the finished character](doc/screenshots/sdf_troll_steps.jpg)<br>
*A troll modelled with distance functions: rough shapes, detailed sculpt, low-poly mesh, baked textures, and the finished
character with hair, moss and trees (not in the repository)*

![Terrain with a flight path, a sonar beam, streamlines, a position error, a spectrogram and a histogram in one figure](doc/screenshots/plot_showcase.jpg)<br>
*A figure made with `threepp.plot`, including the 3D terrain, in about a hundred lines of Python
([plot_showcase.py](python/examples/plot_showcase.py); the terrain and data are synthetic)*

## Applications

![The threepp scene editor](doc/screenshots/bistro_editor.png)

* **`threepp_editor`**: viewport, hierarchy, inspector, undo/redo and a PhysX-backed Play mode, with
  Python behaviour scripts. Scenes save as a single-file `.tpz` archive (or export as three.js JSON)
  with the editor's data in `userData`. `ObjectLoader` reads both, so scenes can also be loaded in any
  threepp program. Prebuilt for Windows: `pip install threepp-editor`.
  See [doc/editor.md](doc/editor.md).
* **`threepp_player`**: a headless version of the same runtime, for CI and batch runs. See [doc/player.md](doc/player.md).

Both build alongside the library in a top-level build (`THREEPP_BUILD_EDITOR`).

## Project status

threepp is built for research, prototyping and teaching, not as a production engine. APIs change,
so pin a tag or commit if you need reproducibility.

The three.js port is the mature layer, and the one most users touch. The simulation layer on top
(the Vulkan renderer, sensors, PhysX, the editor and Python) is under active development and
changes the most. Known limitations:

* The Vulkan backend is built around the ray-tracing extensions (ray query and acceleration
  structures). On a device without them it runs as a raster renderer: shadow maps, sky and
  environment light only, environment-only reflections, no ray-traced AO and no lidar. This fallback
  is tested in CI and by forcing it on RT hardware, but not yet on a real non-RT GPU or on macOS,
  where MoltenVK has no ray tracing. `GLRenderer` is the safer choice there.
* Gaussian splats cast no shadows and are invisible to the ray-traced sensors unless converted to a mesh.
* The editor is tested on OpenGL; its Vulkan viewport is best-effort.
* CI has no GPU. The Vulkan backend runs there on lavapipe with the validation layers enabled, which
  checks for correct API use, not for correct images.

## Example

```cpp
#include "threepp/threepp.hpp"

using namespace threepp;

int main() {

    Canvas canvas{"Demo"};
    GLRenderer renderer{canvas};

    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(75, canvas.aspect(), 0.1f, 100.f);
    camera->position.z = 5;

    OrbitControls controls{*camera, canvas};

    scene->add(HemisphereLight::create());

    auto material = MeshPhongMaterial::create();
    material->color = Color::green;
    auto box = Mesh::create(BoxGeometry::create(), material);
    scene->add(box);

    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer.setSize(size);
    });

    Clock clock;
    canvas.animate([&] {
        box->rotation.y += 1.f * clock.getDelta();
        renderer.render(*scene, *camera);
    });
}
```

Swap `GLRenderer` for `VulkanRenderer` and the scene code stays the same. Math classes are value
types; everything else is created through a static `::create` that returns a `std::shared_ptr`,
and GPU resources are released when the last reference is gone. `threepp/threepp.hpp` covers the
three.js core; `extras/`, `postprocessing/`, `splats/` and the newer objects are included explicitly.

## Python

```shell
pip install threepp
```

Wheels for CPython 3.10 to 3.14 on Windows x64 and manylinux x86_64 carry the OpenGL and Vulkan
renderers and CPU PhysX; the Windows wheels also carry the FSR 3.1 upscaler. macOS builds from
source (OpenGL only). Releases are named by date, so
pin the version you have tested.

```python
import threepp as tp

canvas = tp.Canvas("offscreen", width=800, height=600, headless=True)
renderer = tp.GLRenderer(canvas)

scene = tp.Scene()
camera = tp.PerspectiveCamera(75, 800 / 600, 0.1, 100)
camera.position.z = 5

mat = tp.MeshStandardMaterial(color=0x00aaff, roughness=0.5)
scene.add(tp.Mesh(tp.BoxGeometry(), mat))
scene.add(tp.HemisphereLight())

renderer.render(scene, camera)
pixels = renderer.read_pixels()   # (H, W, 3) uint8 NumPy array
renderer.save_frame("out.png")
```

The module also exposes the Vulkan labels as NumPy arrays, PhysX articulations, CUDA interop and
`threepp.rl`, a GPU-vectorized PPO stack. A headless canvas needs no display, so the same code runs
on Colab and cloud GPUs. [python/README.md](python/README.md) is the full guide, with the extras
(`threepp[rl]`, `threepp[editor]`) and the [Python examples](python/examples).

## Building

All core dependencies are bundled. `CMakePresets.json` holds the configurations CI builds:

| Preset       | What you get                                                                     |
|--------------|----------------------------------------------------------------------------------|
| `gl`         | OpenGL backend, with examples, tests and the editor (start here)                 |
| `gl-debug`   | as `gl`, unoptimised and with debug info                                         |
| `vulkan`     | the deferred Vulkan renderer (Vulkan SDK on PATH, or the vcpkg `vulkan` feature) |
| `vulkan-aaa` | as `vulkan`, plus the FSR 3.1 and DLSS upscalers (Windows)                       |
| `python`     | the pybind11 `threepp` module                                                    |
| `no-glfw`    | build check only: no GLFW frontend, so no rendering                              |
| `wasm`       | Emscripten/WebGL2 examples (needs an activated emsdk)                            |
| `wasm-physx` | as `wasm`, plus PhysX from vcpkg (needs `VCPKG_ROOT` set as well)                |

```shell
cmake --preset gl
cmake --build --preset gl
ctest --preset gl
```

Each preset builds into `build/<preset>`. `cmake --list-presets` also lists the `ci-*` presets the
GitHub workflow runs, and machine-specific presets belong in an untracked `CMakeUserPresets.json`
that inherits from these. Without presets, `cmake -B build` and `cmake --build build` work as
usual; add `-DTHREEPP_USE_EXTERNAL_GLFW=ON` to use a system GLFW.

PhysX is not bundled. It comes from [vcpkg](https://github.com/microsoft/vcpkg) through the
manifest's `physx` feature, which can be enabled with any preset:

```shell
cmake --preset gl -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake -DVCPKG_MANIFEST_FEATURES=physx
```

Without PhysX the build still works, but leaves out the PhysX examples and tests and the editor's physics.

A subset of the examples runs in the browser: **[try them online](https://markaren.github.io/threepp/)**.

vcpkg's `physx` port does not build for WebAssembly, so the repository carries an overlay port,
[`cmake/vcpkg-ports/physx-wasm`](cmake/vcpkg-ports/physx-wasm), that `vcpkg.json` selects for the
`wasm32-emscripten` triplet. It is the same PhysX 5.5 source with a small patch, built CPU only,
single-threaded and with wasm SIMD. The overlay applies when threepp is the top-level project; a
project that consumes threepp and wants PhysX in the browser copies that directory into its own
overlay ports.

Some headers need extra packages when you consume them:

| Header                                                  | Dependency | Notes                                          |
|---------------------------------------------------------|------------|------------------------------------------------|
| ImguiContext                                            | imgui      | Dear ImGui utility; deprecated, use `threepp::ui` |
| Physx\*, ConvexDecomposition                            | physx, v-hacd | Physics simulation and concave colliders    |
| Vulkan\*, SonarSensor, and others                      | Vulkan SDK | Linked only under `THREEPP_WITH_VULKAN`, which the `threepp` target propagates |

## Using threepp in your project

CMake `FetchContent` is the recommended and tested route:

```cmake
include(FetchContent)
FetchContent_Declare(
        threepp
        GIT_REPOSITORY https://github.com/markaren/threepp.git
        GIT_TAG tag_or_branch
        GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(threepp)
target_link_libraries(main PUBLIC threepp::threepp)
```

This builds only the library, and the example assets in
[threepp_data](https://github.com/markaren/threepp_data) are never downloaded. A complete setup is in
[tests/threepp_fetchcontent_test](tests/threepp_fetchcontent_test), and
[threepp_wxwidgets](https://github.com/markaren/threepp_wxwidgets) embeds threepp in a wxWidgets window.
threepp is also on [Conan Center](https://conan.io/center/recipes/threepp), which xmake can consume
too; see [doc/package_managers.md](doc/package_managers.md) for both and their caveats.

## Why?

Because C++ deserves nice things too. Also, because fun.

It also turns out to suit AI-assisted development: a three.js API that models already know, few
dependencies, all source in one repository down to the Vulkan shaders, and headless rendering, so a model can
quickly check the result of a change.

## Gallery

<table>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/crazyflie_workbench_pt.jpg" width="826" alt="A path-traced Crazyflie 2.1 on a workbench beside a desk fan"><br><em>Vulkan, path traced: a Crazyflie 2.1 on a workbench next to a desk fan, from a film where the drone flies on its real firmware; 4104 samples per pixel (scene not in the repository; drone model by Bitcraze, MIT)</em></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/forest_squirrel.jpg" width="826" alt="A red squirrel on a mossy log in a sunlit autumn wood"><br><em>Vulkan: a red squirrel in an autumn forest, generated entirely in code without any model, scan or image files. Film version of the <a href="examples/extras/vegetation/forest_patch.cpp">forest_patch</a> example, with many renders averaged for the background blur</em></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/deer_herd.jpg" width="826" alt="A red deer stag, hinds and a calf running through a meadow"><br><em>Vulkan: red deer running through a generated valley (see the <a href="examples/extras/fauna/deer.cpp">deer</a> and <a href="examples/extras/terrain/valley.cpp">valley</a> examples)</em></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/buggy_drift.jpg" width="826" alt="A buggy driven along a gravel road by an android"><br><em>Vulkan and PhysX: the android driving the <a href="doc/buggy.md">buggy</a> on a gravel road (try it in the <a href="examples/extras/vehicle/buggy.cpp">buggy example</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/eagle_valley.jpg" width="400" alt="A white-tailed eagle over a valley with a road and a river"><br><em>Vulkan: a white-tailed eagle over a generated valley (see the <a href="examples/extras/fauna/eagle.cpp">eagle</a> example)</em></td>
<td align="center"><img src="doc/screenshots/dipper_pool.jpg" width="400" alt="A dipper swimming under water over round stones"><br><em>Vulkan: a dipper diving in a forest stream (film version of the <a href="examples/extras/vegetation/forest_pool.cpp">forest_pool</a> example)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/soft_cake.jpg" width="400" alt="A knife cutting a layer cake"><br><em>Vulkan: cutting a soft-body cake with a knife (see the <a href="examples/objects/soft_cutting.cpp">soft_cutting</a> example)</em></td>
<td align="center"><img src="doc/screenshots/rover_sand.jpg" width="400" alt="Rover on a sand slope"><br><em>Vulkan and Warp: a rover climbing a slope of loose sand simulated as GPU particles, with wheel slip compared to tilt-bed data (<a href="python/examples/rover">rover</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/norvasundet_otter.jpg" width="400" alt="An Otter X sea drone in a digital twin of a waterfront in Ålesund"><br><em>Vulkan: an Otter X sea drone in a digital twin of a waterfront in Ålesund, modelled from Kartverket lidar and sea charts (scene not in the repository)</em></td>
<td align="center"><img src="doc/screenshots/gl_showpiece.jpg" width="400" alt="OpenGL showpiece"><br><em>OpenGL: environment lighting, glass, soft shadows, GTAO, bloom and outlines (<a href="examples/misc/showpiece.cpp">showpiece</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/vulkan_fire.png" width="400" alt="GPU particle field"><br><em>Vulkan: a campfire made with <code>ParticleField</code> and volumetric rendering (<a href="examples/vulkan/vulkan_fire.cpp">vulkan_fire</a>)</em></td>
<td align="center"><img src="doc/screenshots/gl_fr3_depth.jpg" width="400" alt="Franka FR3 with a depth camera"><br><em>OpenGL: a Franka FR3 scanning a tray with a wrist-mounted depth camera, positioned with IK (from lesson 2, <a href="https://github.com/markaren/threepp-lessons/blob/main/films/depth_map.py">depth_map.py</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/gl_sphero_rvr.jpg" width="400" alt="Sphero RVR following a ball"><br><em>OpenGL: a Sphero RVR following a ball using its onboard camera, controlled with the same two drive commands as the real robot (<a href="examples/projects/SpheroControl">SpheroControl</a>)</em></td>
<td align="center"><img src="doc/screenshots/gl_studio.jpg" width="400" alt="OpenGL studio scene"><br><em>OpenGL from Python: soft shadows, ambient occlusion and a selection outline (<a href="python/examples/gl_studio.py">gl_studio.py</a>)</em></td>
</tr>
</table>

## License

threepp is [MIT-licensed](LICENSE). It ports the API and shaders of
[three.js](https://github.com/mrdoob/three.js) (MIT) and bundles or fetches a number of third-party
libraries and assets; see [THIRD_PARTY.md](THIRD_PARTY.md) for the full index, including the parts
that are *not* MIT (the optional NVIDIA DLSS SDK, and the Boston Dynamics Spot model in `threepp_data`).
