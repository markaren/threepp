# Vision examples

Course examples built on `threepp.vision` (see `python/threepp/vision/README.md`).

| example | what it shows |
|---|---|
| `calibration_bench/` | Render a checkerboard set with known intrinsics, Brown-Conrady distortion and poses (`render_calibration_set.py`), calibrate it with plain OpenCV (`calibrate.py`) and compare the estimate with the truth. |
| `camera_realism.py` | From a perfect pinhole render to a camera frame. `--sheet`: one bench scene with lens distortion, vignetting, lateral chromatic aberration and sensor noise added one at a time, then the Bayer mosaic demosaiced with the bilinear baseline (false colour on edges). `--demosaic`: zone plate and Siemens star through an RGGB mosaic and bilinear demosaic, with the error and the PSNR. `--film`: global against rolling shutter, side by side, on a sweeping pole and a spinning propeller. |

    python camera_realism.py --all --out out

`--backend auto|vulkan|gl` picks the renderer (auto = Vulkan when available, else OpenGL).
`--sheet` runs on both (on GL it is written as `camera_realism_sheet_gl.png`, and ISO 3200 is
reproduced with a 32x smaller full well, GL having no physical camera); `--film` needs the
Vulkan renderer (the rolling shutter gathers along motion vectors, which GL does not
render); `--demosaic` is numpy only.
