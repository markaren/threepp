# Calibration bench

Render a checkerboard calibration set with a KNOWN camera (1/2.3" sensor, 4.8 mm lens),
KNOWN Brown-Conrady distortion and KNOWN board poses, then calibrate it with plain
OpenCV and compare the result with the truth.

Step 1, in a Python that has threepp with Vulkan:

    python render_calibration_set.py --out calib_set            # add --noise for sensor noise

Step 2, in any Python with numpy + OpenCV (no threepp needed):

    python calibrate.py calib_set

`calibrate.py` prints recovered vs true fx, fy, cx, cy, k1, k2, p1, p2, k3, the per-view
reprojection RMS and pose error, and the residual of the detected corners against the
TRUE projection (fitted as a constant offset plus a scale). It exits non-zero if fx / fy
are off by more than 0.5 %, cx / cy by more than 1 px, or the mean RMS exceeds 0.3 px.

Things to discuss with students:

* `calibrateCamera` trades the principal point against the free board poses, so cx, cy
  are its least certain parameters; the truth-projection residual shows a half-pixel
  convention difference the calibration alone cannot.
* Fix the distortion (`CALIB_FIX_K1 | ...`) or drop views and watch fx, cx move.
* `--no-distortion` renders a pinhole lens: the recovered k's should come out near zero.
