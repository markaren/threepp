"""Calibrate the rendered camera with OpenCV and compare with the truth.

Step 2 of the calibration bench. Needs only numpy and OpenCV (no threepp), so it runs in a
course's own environment:

    python calibrate.py calib_set

Reads ``calib_set/view_*.png`` and ``calib_set/truth.json`` (from
render_calibration_set.py), finds the checkerboard corners (``findChessboardCorners`` +
``cornerSubPix``), runs ``cv2.calibrateCamera`` with the full 5-coefficient
Brown-Conrady model, and prints recovered vs true intrinsics and distortion, the per-view
reprojection RMS and the per-view pose error against the true poses.

Exit status is non-zero if fx or fy is off by more than 0.5 %, cx or cy by more than
TOL_C_PX, the mean reprojection RMS exceeds 0.3 px, or the detected corners differ from the
TRUE projection (below) by a constant offset of more than a quarter pixel or a scale error
of more than 0.1 %.

A note on cx, cy: OpenCV puts pixel CENTRES on integer coordinates, so the exact centre
of a W-pixel-wide image is x = (W - 1) / 2, and the renderer's ``camera_intrinsics`` uses
the same convention. The table also prints that reference. ``calibrateCamera`` is a poor
judge of it: it trades the principal point against the free board poses and the distortion,
so its cx scatters by about a pixel from one pose set to the next. The last block is the
sharp test: the detected corners against the TRUE projection, where nothing is free, so a
half-pixel convention mismatch shows as a constant offset of 0.5 px.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TOL_F_REL = 0.005
TOL_C_PX = 3.0      # calibrateCamera's free principal point: over five pose sets the scatter was
                    # 0.5 px rms in cx, 1.0 px in cy, worst 1.5 px (fx wanders by up to 0.14 %)
TOL_RMS = 0.3
TOL_OFFSET_PX = 0.25  # detected corners vs the TRUE projection: nothing is free there
TOL_SCALE_REL = 0.001


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    truth = json.loads((folder / "truth.json").read_text())
    W, H = truth["image_size"]
    pattern = tuple(truth["pattern_size"])
    objp = np.array(truth["object_points"], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    obj_pts, img_pts, used = [], [], []
    for v in truth["views"]:
        gray = cv2.imread(str(folder / v["file"]), cv2.IMREAD_GRAYSCALE)
        ok, corners = cv2.findChessboardCorners(gray, pattern,
                                                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            print(f"{v['file']}: board NOT found, skipped")
            continue
        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), crit)
        # The detector may start from either end of an (asymmetric) board; orient it to the
        # true first corner so the recovered poses are comparable with the truth.
        ref, _ = cv2.projectPoints(objp[[0, -1]], np.array(v["rvec"]), np.array(v["tvec"]),
                                   np.array([[truth["camera_intrinsics"]["fx"], 0, truth["camera_intrinsics"]["cx"]],
                                             [0, truth["camera_intrinsics"]["fy"], truth["camera_intrinsics"]["cy"]],
                                             [0, 0, 1]]), np.array(truth["distortion"]))
        c = corners.reshape(-1, 2)
        if np.linalg.norm(c[0] - ref[0, 0]) > np.linalg.norm(c[0] - ref[1, 0]):
            corners = corners[::-1].copy()
        obj_pts.append(objp)
        img_pts.append(corners)
        used.append(v)
    if len(used) < 5:
        sys.exit(f"only {len(used)} views with a detected board; need at least 5")

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, (W, H), None, None)
    dist = dist.ravel()
    t = truth["camera_intrinsics"]
    td = truth["distortion"]

    print(f"\n{len(used)} of {len(truth['views'])} views, image {W}x{H}, overall RMS {rms:.4f} px\n")
    print(f"{'param':6s} {'recovered':>12s} {'truth':>12s} {'diff':>10s}")
    rows = [("fx", K[0, 0], t["fx"]), ("fy", K[1, 1], t["fy"]), ("cx", K[0, 2], t["cx"]),
            ("cy", K[1, 2], t["cy"])]
    rows += [(n, dist[i], td[i]) for i, n in enumerate(["k1", "k2", "p1", "p2", "k3"])]
    for n, r, tr in rows:
        print(f"{n:6s} {r:12.5f} {tr:12.5f} {r - tr:+10.5f}")
    print(f"\nOpenCV centre of the image: ((W-1)/2, (H-1)/2) = ({(W - 1) / 2:.1f}, {(H - 1) / 2:.1f}); "
          f"recovered - that = ({K[0, 2] - (W - 1) / 2:+.3f}, {K[1, 2] - (H - 1) / 2:+.3f}) px")

    print(f"\n{'view':10s} {'rms px':>7s} {'rot err deg':>12s} {'trans err mm':>13s}")
    per_view = []
    for i, v in enumerate(used):
        proj, _ = cv2.projectPoints(obj_pts[i], rvecs[i], tvecs[i], K, dist)
        e = np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts[i].reshape(-1, 2)) ** 2, 1)))
        per_view.append(e)
        Rr, _ = cv2.Rodrigues(rvecs[i])
        Rt, _ = cv2.Rodrigues(np.array(v["rvec"]))
        ang = np.degrees(np.arccos(np.clip((np.trace(Rr.T @ Rt) - 1) / 2, -1, 1)))
        dt = 1000 * np.linalg.norm(tvecs[i].ravel() - np.array(v["tvec"]))
        print(f"{v['file']:10s} {e:7.4f} {ang:12.4f} {dt:13.3f}")
    mean_rms = float(np.mean(per_view))
    print(f"\nmean per-view RMS {mean_rms:.4f} px")

    # The sharper check: the detected corners against the TRUE projection (true K as the
    # renderer reports it, true distortion, true pose). calibrateCamera trades the principal
    # point against the free poses, so a constant half-pixel shift barely moves its cx;
    # here nothing is free. Fit residual = a + s * (p - c): `a` is a constant pixel offset
    # (zero when the reported cx, cy are OpenCV's), `s` a focal-length (scale) error.
    Kt = np.array([[t["fx"], 0, t["cx"]], [0, t["fy"], t["cy"]], [0, 0, 1]])
    E, P = [], []
    for i, v in enumerate(used):
        ref, _ = cv2.projectPoints(objp, np.array(v["rvec"]), np.array(v["tvec"]), Kt, np.array(td))
        ref = ref.reshape(-1, 2)
        E.append(img_pts[i].reshape(-1, 2) - ref)
        P.append(ref - Kt[:2, 2])
    E, P = np.concatenate(E), np.concatenate(P)
    A = np.zeros((2 * len(P), 4))
    A[0::2, 0], A[1::2, 1], A[0::2, 2], A[1::2, 3] = 1, 1, P[:, 0], P[:, 1]
    sol, *_ = np.linalg.lstsq(A, E.reshape(-1), rcond=None)
    print(f"\ndetected - true projection: constant offset ({sol[0]:+.3f}, {sol[1]:+.3f}) px, "
          f"scale error ({100 * sol[2]:+.4f}, {100 * sol[3]:+.4f}) %, "
          f"rest {np.sqrt(np.mean((E.reshape(-1) - A @ sol) ** 2) * 2):.3f} px rms")

    fails = []
    if abs(sol[0]) > TOL_OFFSET_PX or abs(sol[1]) > TOL_OFFSET_PX:
        fails.append(f"detected corners sit ({sol[0]:+.3f}, {sol[1]:+.3f}) px from the true projection "
                     f"(limit {TOL_OFFSET_PX} px): the reported cx, cy and the image do not share a pixel "
                     "convention (OpenCV puts pixel centres on integers)")
    if abs(sol[2]) > TOL_SCALE_REL or abs(sol[3]) > TOL_SCALE_REL:
        fails.append(f"detected corners are scaled ({100 * sol[2]:+.4f}, {100 * sol[3]:+.4f}) % against the "
                     f"true projection (limit {100 * TOL_SCALE_REL} %)")
    for n, r, tr in rows[:2]:
        if abs(r - tr) / tr > TOL_F_REL:
            fails.append(f"{n} off by {100 * (r - tr) / tr:+.3f} % (limit {100 * TOL_F_REL} %)")
    for n, r, tr in rows[2:4]:
        if abs(r - tr) > TOL_C_PX:
            fails.append(f"{n} off by {r - tr:+.3f} px (limit {TOL_C_PX} px)")
    if mean_rms > TOL_RMS:
        fails.append(f"mean RMS {mean_rms:.3f} px > {TOL_RMS}")
    if fails:
        print("\nFAIL: " + "; ".join(fails))
        sys.exit(1)
    print("\nPASS: recovered intrinsics agree with the renderer's truth")


if __name__ == "__main__":
    main()
