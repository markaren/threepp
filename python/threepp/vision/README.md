# threepp.vision

Machine-vision course material built on the renderer's ground truth. A rendered camera
knows its exact intrinsics, its exact lens distortion, the exact pose of every object
and which object every pixel shows; this package turns that into the arrays and files a
vision exercise uses, so a student's estimate can be checked against the truth.

| module | what it gives you |
|---|---|
| `threepp.vision.targets` | checkerboard, circle grids, ChArUco / ArUco (with `cv2.aruco`) as image + physically sized mesh + `object_points`; OpenCV <-> threepp pose helpers (`opencv_pose_to_threepp`, `place_object`, `place_camera`, `project_points`, numpy `rodrigues`) |
| `threepp.vision.labels` | boxes and masks from `read_instance_ids` / `read_class_ids`; YOLO and COCO writers; `DatasetWriter` for an Ultralytics dataset folder |
| `threepp.vision.raw` | simulated Bayer mosaic (RGGB / BGGR / GRBG / GBRG), bilinear demosaic, sRGB <-> linear, PSNR, zone plate and Siemens star test images |

Pure Python + numpy. Only mesh building imports the compiled core; only ChArUco / ArUco
need OpenCV. `import threepp` does not load this package.

## Conventions

| | OpenCV | threepp / three.js |
|---|---|---|
| camera axes | +X right, +Y **down**, +Z **forward** | +X right, +Y **up**, looks down **-Z** |
| conversion | `X_threepp = F X_cv`, `F = diag(1, -1, -1)` (180 degrees about X; its own inverse) | |
| object pose | `(rvec, tvec)`: `X_cam = R X_obj + t` | `targets.opencv_pose_to_threepp(rvec, tvec)` = `F [R t]` |
| board frame | origin at the first inner corner, +X along a row, +Y down the columns, +Z into the board | `Board.mesh`: centred, printed face towards +Z, image top towards +Y; `Board.object_to_mesh` maps one to the other |
| pixel coordinates | pixel **centres** on integers; image spans [-0.5, W - 0.5] | AOVs and `read_pixels()`: row-major, top-left origin |
| principal point | centred camera: `cx = (W - 1) / 2` | `renderer.camera_intrinsics` is OpenCV's: `cx = (W - 1) / 2`. COLMAP / nerfstudio / 3DGS count from the pixel edge (pixel `i` centred on `i + 0.5`): add 0.5 |

Units: metres for geometry, pixels for images.

### Ground-truth images (Vulkan renderer)

`renderer.render_scale` is 0.67 by default: the picture has the canvas's size and every other
image below is 0.67 of it each way, and so is `camera_intrinsics`. For labels in the picture's pixels:

```python
renderer.render_scale = 1.0        # before the first render
```

| call | array | meaning |
|---|---|---|
| `read_pixels()` | (H, W, 3) uint8 | final frame, DISPLAY-referred (tone mapped, sRGB) |
| `read_depth(scene, cam)` | (H, W) float32 | planar depth along the camera axis, scene units; background = far plane |
| `read_normals_float(scene, cam)` | (H, W, 3) float32 | world-space unit normals |
| `read_motion(scene, cam)` | (H, W, 2) float32 | pixel flow, previous - current, +x right, +y down |
| `read_instance_ids(scene, cam)` | (H, W) uint32 | stable per-object id, 0 = sky; pin with `set_instance_id` |
| `read_class_ids(scene, cam)` | (H, W) uint32 | 8-bit semantic class from `set_class_id`, 0 = unset |
| `read_aovs_typed(scene, cam, [...])` | dict | several of the above from ONE render |
| `camera_intrinsics` | dict fx, fy, cx, cy, width, height | valid after the first render |

Lens distortion (`set_lens_distortion('brown_conrady', k1=, k2=, p1=, p2=, k3=)`) takes
OpenCV's coefficients and applies to the colour frame AND the AOVs; barrel lenses
(k1 < 0) want `renderer.lens_overscan = 1.2` or so.

### Camera frames on the OpenGL renderer

`tp.GLRenderer` has the same image-space camera model, with the same names, defaults and
maths, so a script written for one backend runs on the other (`render_calibration_set.py`
and `camera_realism.py` take `--backend auto|vulkan|gl`):

| on GL | |
|---|---|
| `read_pixels()`, `camera_intrinsics` | yes; intrinsics in drawing-buffer pixels of the viewport rendered into |
| `set_lens_distortion`, `lens_overscan` | Same as Vulkan: Brown-Conrady fully; `'fisheye'` renders the camera's pinhole plus up to four side views (past 90 degrees off axis, full resolution; each side view is one more scene render); overscan applies to Brown-Conrady only |
| `set_vignetting`, `set_chromatic_aberration` | yes, same laws (cos^4 + mechanical, red/blue magnification, green untouched) |
| `set_lens_softness` | yes, the same Gaussian in linear light |
| `set_sensor_noise`, `reset_sensor_noise` | yes; ISO gain is 1 (no physical camera on GL), dark current over 1/125 s |
| `set_instance_id`, `set_class_id`, `read_instance_ids`, `read_class_ids`, `read_aovs_typed` (rgb and ids) | yes: the labels take one extra pass, go through the same lens as the picture, and need no ray tracing. A soft-edged blended card is one shape on GL and a dither on Vulkan |
| rolling shutter, the other AOVs (depth, normals, motion, albedo) | no: Vulkan only |

The GL effects apply to renders into the screen (the default framebuffer), not to render
targets. Measured (`tests/renderers/SensorStageParity_test.cpp`): the same scene through
the same lens, vignette and aberration lands within 0.004 px of Vulkan's, the vignette
ratios agree to 1e-4, the sensor noise is the same numbers as Vulkan's (byte for byte on a
flat grey frame, within one level on a coloured one), and the calibration bench passes on
GL (corner offset 0.003 px, scale 0.003 %, at the 16x MSAA the script asks for).

### Box convention (`labels`)

`x0, y0` = first object pixel, `x1, y1` = one past the last (exclusive), pixel-edge
coordinates. COCO `bbox = [x0, y0, x1 - x0, y1 - y0]`; YOLO centre / size are these
divided by the image size. COCO `area` is the visible pixel count.

### Unlit targets

`Board.mesh` uses a `MeshStandardMaterial` with black `color`, roughness 1, the pattern in
`emissive_map` and emissive white, so it shows the pattern itself on both renderers. A light
adds a little diffuse on top; a `MeshBasicMaterial`, which no light reaches, is the choice for
a brightly lit scene of your own. Measured with a dim hemisphere light: white squares >= 0.9, black <= 0.05
of full scale (`tests/test_vision_targets.py`).

## How a course uses it

1. **Calibration**: `python/examples/vision/calibration_bench/`: render a set with known
   intrinsics, distortion and poses (threepp), calibrate it with plain OpenCV, compare.
2. **Pose estimation**: place a board with `place_object(board.mesh, cam, rvec, tvec,
   object_to_local=board.object_to_mesh)`, render, `cv2.solvePnP`, compare with `rvec, tvec`.
3. **Detection datasets**: set `renderer.render_scale = 1.0` (Vulkan), tag meshes with
   `set_class_id`, render many randomised frames,
   feed `rgb, instance_ids, class_ids` to `labels.DatasetWriter`, train YOLO on it.
4. **Image formation**: `raw.bayer_mosaic` -> `raw.demosaic_bilinear` -> `raw.psnr` on a
   render and on `raw.zone_plate()`; see why fine detail turns into false colour.

The colour frame is display-referred 8-bit: a RAW built from it is a model of the mosaic,
not of a sensor's raw numbers (see the `raw` docstring).
