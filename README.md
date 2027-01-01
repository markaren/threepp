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

![An Otter X sea drone in a digital twin of a waterfront in Ålesund](doc/screenshots/norvasundet_otter.jpg)<br>
*An Otter X sea drone under way in a digital twin of a real waterfront in Ålesund, Norway, modelled
from Kartverket lidar and sea charts and rendered by the Vulkan backend: the water reflects the
moored boats and the buildings ashore (the scene is not in the repository)*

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
  GPU occlusion culling, and a path tracer that renders the same scene as a reference still
* `Ocean` (Vulkan): three-cascade FFT water with foam, wind, JONSWAP fetch and an underwater view
* `ParticleField`: GPU particles for fire, smoke, snow, rain and physics-coupled grains, drawn as
  meshes or billboards, or marched as participating media (OpenGL: the billboards of its emitters, and
  the media of CPU-driven fields, such as `FireEffect`)
* Gaussian splatting: `SplatCloud` renders `.ply` and SOG scans on both backends, and a scan can be
  baked into a triangle surface for physics and sensors ([doc/vulkan_splats.md](doc/vulkan_splats.md))
* Virtualized geometry (Vulkan): static meshes of tens of thousands of triangles or more are cut into
  clusters with a hierarchy of simplified levels, and the primary view draws, from a GPU cull, the clusters it
  can see at about a pixel of error: the triangles drawn follow the pixels, not the scene
  ([doc/vulkan_virtualized_geometry.md](doc/vulkan_virtualized_geometry.md))

**Simulation and perception**

* Ground-truth labels: stable instance ids and semantic classes per pixel on both backends
  (`readLabels`), through the same lens as the picture, and metric depth, normals and motion from
  the G-buffer (Vulkan); `addView` renders a whole camera rig from one scene build
* Simulated sensors: lidar (VLP-16, HDL-32E, OS1-64, OS0-128 patterns), imaging sonar and marine
  radar (both Vulkan), depth, colour and event cameras, IMU, joint encoders, contact and
  force/torque. Seeded and sim-clock stamped: drive `setSimTime` from the same clock and a frame
  replays bit for bit
* A physical camera: exposure from aperture, shutter and ISO, OpenCV intrinsics, lens distortion
  applied to both image and labels, and sensor noise
* PhysX: rigid bodies, articulations built from URDF/xacro with PD drives, tendons and cables, soft
  bodies, GPU particles, vehicles, character controllers and V-HACD convex decomposition, plus a
  damped-least-squares IK solver
* Cloth for flags, sails and curtains (`ClothMesh`) and for clothes on a moving character (`Garment`),
  simulated on the CPU
* Hair strand by strand: up to some hundred thousand of them on a character's bones, moved in a compute
  pass, with fewer drawn the further away they are (`Hair`)
* Running water: brooks, rapids, falls and sluices over any bed, shallow-water equations solved on
  the GPU for both backends (`River`)
* Soft and granular ground from Python on NVIDIA Warp: Bekker-Wong mud and snow, and MLS-MPM grains
  that carry a wheel, checked against terramechanics data
* Zero-copy CUDA interop: an external producer such as NVIDIA Warp writes vertex buffers in place,
  and rendered frames come back as CUDA tensors

**Content and tooling**

* Procedural terrain, rocks, trees, wild plants, grass, fences, conveyors, pallet racks, factory halls, ladders and
  bird flocks; real-world terrain built from Norwegian open data (`terrain::GeoScene`)
* Roads, walkways, forest trails, streams and pole lines from a few points on the map (`terrain::Corridors`): the ground is
  graded to them, the trees in their way go, junctions, roundabouts and crossings get their marks and signs, guardrails
  stand along the drops, tunnels go through the hills, trails wind along the slopes and round the trees, and streams dig their beds and get
  bridges, culverts and logs over them
* Audio via [miniaudio](https://miniaud.io/docs/manual/index.html), with ray-traced occlusion and reverb (`AcousticScene`)
* [Plotting](doc/plot.md): lines, bars, distributions, fields, spectrograms and lit 3D surfaces, saved as PNG, SVG or
  PDF without a GPU, shown live in a window or a panel, or standing in the scene
* A playable [character](doc/character.md): a built-in android whose steps are planned on the actual ground, stairs
  and slopes included, who climbs ladders hand over hand, and a controller that needs no physics engine
* A [buggy](doc/buggy.md) to drop into a scene: a 4x4 with working suspension, every part of it computed, that the
  character gets into and drives, with PhysX or without
* A warehouse to work in (`industrial::Warehouse`), and a reach truck that fetches and stores its pallets by the codes
  on the racks, lifting them with nothing but its forks in PhysX (`vehicle::ReachTruckPilot`)
* A native [user interface](doc/ui.md): panels, controls, plots and labels styled with CSS, over the
  picture or on an object in the scene. The [Dear ImGui](https://github.com/ocornut/imgui) helpers are deprecated
* Builds on Windows, Linux, macOS, MinGW and with Emscripten

![Terrain with a flight path, a sonar beam, streamlines, a position error, a spectrogram and a histogram in one figure](doc/screenshots/plot_showcase.jpg)<br>
*One figure drawn by `threepp.plot`, the terrain included, from about a hundred lines of Python
([plot_showcase.py](python/examples/plot_showcase.py); the fjord and the data are made up)*

## Applications

![The threepp scene editor](doc/screenshots/bistro_editor.png)

* **`threepp_editor`**: viewport, hierarchy, inspector, undo/redo and a PhysX-backed Play mode, with
  Python behaviour scripts. Scenes save as a single-file `.tpz` archive (or export as three.js JSON)
  with the editor's data in `userData`, and `ObjectLoader` reads both, so they also run in an
  ordinary threepp program. Prebuilt for Windows: `pip install threepp-editor`.
  See [doc/editor.md](doc/editor.md).
* **`threepp_player`**: the same play runtime, headless, for CI and batch episodes. See [doc/player.md](doc/player.md).

Both build alongside the library in a top-level build (`THREEPP_BUILD_EDITOR`).

## Project status

threepp is built for research, prototyping and teaching, not as a production engine. APIs change,
so pin a tag or commit if you need reproducibility.

The three.js port is the mature layer, and the one most users touch. The simulation layer on top
(the Vulkan renderer, sensors, PhysX, the editor and Python) is where development goes, and it
moves fastest. Limits worth knowing:

* The Vulkan backend is built around the ray-tracing extensions (ray query and acceleration
  structures). On a device without them it runs as a raster renderer: shadow maps, sky and
  environment light only, environment-only reflections, no ray-traced AO and no lidar. That fallback
  is exercised by forcing it on RT hardware and in CI, not yet on a real non-RT GPU or on macOS,
  where MoltenVK has no ray tracing. `GLRenderer` is the conservative choice.
* Gaussian splats cast no shadows and are invisible to the ray-traced sensors unless baked into a surface.
* The editor is tested on OpenGL; its Vulkan viewport is best-effort.
* CI has no GPU. The Vulkan backend runs there on lavapipe under the validation layers, which gates
  spec correctness, not pixels.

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
and GPU resources are released when the last reference goes. `threepp/threepp.hpp` covers the
three.js core; `extras/`, `postprocessing/`, `splats/` and the newer objects are included explicitly.

## Python

```shell
pip install threepp
```

Wheels for CPython 3.10 to 3.14 on Windows x64 and manylinux x86_64 carry the OpenGL and Vulkan
renderers and CPU PhysX; the Windows wheels also carry the FSR 3.1 upscaler. macOS builds from
source (OpenGL only). Releases are named by date; pin
the one you tested.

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
manifest's `physx` feature, which any preset takes on the command line:

```shell
cmake --preset gl -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake -DVCPKG_MANIFEST_FEATURES=physx
```

Without it the build succeeds and the PhysX examples, tests and the editor's physics are left out.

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

Consumed this way only the library builds, and the example assets in
[threepp_data](https://github.com/markaren/threepp_data) are never downloaded. A complete setup is in
[tests/threepp_fetchcontent_test](tests/threepp_fetchcontent_test), and
[threepp_wxwidgets](https://github.com/markaren/threepp_wxwidgets) embeds threepp in a wxWidgets window.
threepp is also on [Conan Center](https://conan.io/center/recipes/threepp), which xmake can consume
too; see [doc/package_managers.md](doc/package_managers.md) for both and their caveats.

## Why?

Because C++ deserves nice things too. Also, because fun.

It also turns out to suit AI-assisted development: a three.js API that models already know, few
dependencies, first-party source all the way down to the Vulkan shaders, and a short loop from code
to a rendered image that can be captured headless and judged.

## Gallery

<table>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/crazyflie_workbench_pt.jpg" width="826" alt="A path-traced Crazyflie 2.1 on a workbench beside a desk fan"><br><em>Vulkan, path traced: a Crazyflie 2.1 back on a boat-shed workbench after a flight on its real firmware, the desk fan that pushed it still streaming its ribbons; the last frame of a film, traced to 4104 samples (the scene and the flight are not in the repository; drone model by Bitcraze, MIT)</em></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/runde_puffin.jpg" width="826" alt="A puffin on a rock below Runde lighthouse"><br><em>Vulkan, path traced and graded afterwards: a puffin below Runde lighthouse, the bird modelled in code feather by feather, the headland built on 1 m terrain with scanned rock and sky (the scene is not in the repository; terrain © Kartverket, CC BY 4.0; buildings © OpenStreetMap contributors; scans from Poly Haven, CC0)</em></td>
</tr>
<tr>
<td align="center" colspan="2"><img src="doc/screenshots/gl_salamander.jpg" width="826" alt="A fire salamander walking past moss"><br><em>OpenGL from Python: a fire salamander sculpted, thinned, unwrapped, painted and walking on its own bones, in one file with no model or picture behind it (<a href="python/examples/salamander.py">salamander.py</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/rover_sand.jpg" width="400" alt="Rover on a sand slope"><br><em>Vulkan and Warp: a rover climbs loose sand in GPU grains, with slip plotted against tilt-bed data (<a href="python/examples/rover">rover</a>)</em></td>
<td align="center"><img src="doc/screenshots/gl_showpiece.jpg" width="400" alt="OpenGL showpiece"><br><em>OpenGL: room lighting, glass, soft shadows, GTAO, bloom and outline in one frame (<a href="examples/misc/showpiece.cpp">showpiece</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/spot_slam.png" width="400" alt="Spot RL gait, procedural forest"><br><em>Vulkan: an RL-trained Spot walks a procedural forest while its depth camera builds a live SLAM surface (<a href="python/examples/spot/spot_slam.py">spot_slam.py</a>)</em></td>
<td align="center"><img src="doc/screenshots/gl_studio.jpg" width="400" alt="OpenGL studio scene"><br><em>OpenGL from Python: soft shadows, ambient occlusion and a selection outline (<a href="python/examples/gl_studio.py">gl_studio.py</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/vulkan_fire.png" width="400" alt="GPU particle field"><br><em>Vulkan: a campfire <code>ParticleField</code>, marched as participating media (<a href="examples/vulkan/vulkan_fire.cpp">vulkan_fire</a>)</em></td>
<td align="center"><img src="doc/screenshots/gl_fr3_depth.jpg" width="400" alt="Franka FR3 with a depth camera"><br><em>OpenGL: a depth camera on a Franka FR3, placed by IK, scans a tray (lesson part 2, <a href="https://github.com/markaren/threepp-lessons/blob/main/films/depth_map.py">depth_map.py</a>)</em></td>
</tr>
<tr>
<td align="center"><img src="doc/screenshots/gl_sphero_rvr.jpg" width="400" alt="Sphero RVR following a ball"><br><em>OpenGL: a Sphero RVR follows a ball by what its own camera sees, driven through the real robot's two drive commands (<a href="examples/projects/SpheroControl">SpheroControl</a>)</em></td>
<td align="center"><img src="doc/screenshots/tiger_svg.png" width="400" alt="SVG loader"><br><em>OpenGL and Vulkan: the SVG loader (<a href="examples/loaders/svg_loader.cpp">svg_loader</a>)</em></td>
</tr>
</table>

## License

threepp is [MIT-licensed](LICENSE). It ports the API and shaders of
[three.js](https://github.com/mrdoob/three.js) (MIT) and bundles or fetches a number of third-party
libraries and assets; see [THIRD_PARTY.md](THIRD_PARTY.md) for the full index, including the parts
that are *not* MIT (the optional NVIDIA DLSS SDK, and the Boston Dynamics Spot model in `threepp_data`).
