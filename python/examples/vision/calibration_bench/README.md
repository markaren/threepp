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
