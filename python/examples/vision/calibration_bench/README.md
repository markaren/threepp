# Calibration bench

Render a checkerboard calibration set with a KNOWN camera (1/2.3" sensor, 4.8 mm lens),
KNOWN Brown-Conrady distortion and KNOWN board poses, then calibrate it with plain
OpenCV and compare the result with the truth.

Step 1, in a Python that has threepp:

    python render_calibration_set.py --out calib_set            # add --noise for sensor noise

`--backend auto|vulkan|gl` picks the renderer: auto (the default) takes Vulkan when the
build and the machine have it, else OpenGL. Both apply the same lens, overscan and noise
and report the same `camera_intrinsics`; `truth.json` records which one rendered. Measured
at 960x540, 20 views, seed 7 (detected corners against the true projection):

| renderer | constant offset | scale | rest | mean per-view RMS |
|---|---|---|---|---|
| Vulkan (DLSS) | (+0.09, -0.06) px | 0.02 % | 0.10 px | 0.08 px |
| GL, 16x MSAA (what the script uses) | (+0.000, +0.003) px | 0.003 % | 0.14 px | 0.13 px |
| GL, 4x MSAA (the canvas default) | (+0.013, +0.005) px | 0.006 % | 0.25 px | 0.23 px |

The camera model is exact on GL (offset zero). The "rest" is how well the antialiased
edges let `cornerSubPix` place a corner, which 4x coverage steps degrade: Vulkan with DLSS
and FSR off and 4x MSAA gives the same 0.23 px, and an anisotropic filter on the board
texture changes nothing (0.247 px). Vulkan keeps a small constant offset of about (+0.07,
-0.05) px in this bench, also with DLSS off ((+0.069, -0.048) px); GL shows none and the
unjittered ball test (`VulkanIntrinsicsPixelCentre_test`, which places balls through the
same K) shows none, so it sits in how Vulkan resolves these frames, not in the camera
model. Not traced further.

Step 2, in any Python with numpy + OpenCV (no threepp needed):

    python calibrate.py calib_set

`calibrate.py` prints recovered vs true fx, fy, cx, cy, k1, k2, p1, p2, k3, the per-view
reprojection RMS and pose error, and the residual of the detected corners against the
TRUE projection (fitted as a constant offset plus a scale). It exits non-zero if fx / fy
are off by more than 0.5 %, cx / cy by more than 3 px, the mean RMS exceeds 0.3 px, or the
detected corners sit more than a quarter pixel (constant offset) or 0.1 % (scale) from the
true projection.

Things to discuss with students:

* `calibrateCamera` trades the principal point against the free board poses, so cx, cy
  are its least certain parameters; the truth-projection residual (detected corners against
  the true K, distortion and pose, nothing free) is the sharper check, and shows a
  half-pixel convention difference that the calibration alone cannot. OpenCV puts pixel
  centres on integers, so a centred W-wide camera has cx = (W - 1) / 2.
* Render with `--seed 1`, `--seed 2`, ... (other board poses, same camera): the recovered
  cx, cy move by up to about 1.5 px and fx by up to 0.14 % (measured over five pose sets
  at 960 x 540) while the truth-projection residual stays at 0.1 px rms with a 0.02 %
  scale error. The images did not get worse; the estimate is that uncertain.
* Fix the distortion (`CALIB_FIX_K1 | ...`) or drop views and watch fx, cx move.
* `--no-distortion` renders a pinhole lens: the recovered k's should come out near zero.
