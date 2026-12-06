# Vision examples

Course examples built on `threepp.vision` (see `python/threepp/vision/README.md`).

| example | what it shows |
|---|---|
| `calibration_bench/` | Render a checkerboard set with known intrinsics, Brown-Conrady distortion and poses (`render_calibration_set.py`), calibrate it with plain OpenCV (`calibrate.py`) and compare the estimate with the truth. |
| `camera_realism.py` | From a perfect pinhole render to a camera frame. `--sheet`: one bench scene with lens distortion, vignetting, lateral chromatic aberration and sensor noise added one at a time, then the Bayer mosaic demosaiced with the bilinear baseline (false colour on edges). `--demosaic`: zone plate and Siemens star through an RGGB mosaic and bilinear demosaic, with the error and the PSNR. `--film`: global against rolling shutter, side by side, on a sweeping pole and a spinning propeller. |

    python camera_realism.py --all --out out

`--sheet` and `--film` need the Vulkan renderer; `--demosaic` is numpy only.
