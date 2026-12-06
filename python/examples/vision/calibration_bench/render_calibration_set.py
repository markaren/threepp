"""Render a camera-calibration image set with KNOWN intrinsics, distortion and poses.

Step 1 of the calibration bench (step 2 is calibrate.py, which runs in any Python with
OpenCV and does not need threepp). This script needs a threepp build with Vulkan.

    python render_calibration_set.py --out calib_set [--views 20] [--noise]

The camera is a real one, set the real way: a 1/2.3" sensor (6.3 mm wide) behind a 4.8 mm
lens, ``cam.film_gauge = 6.3; cam.set_focal_length(4.8)``. The lens gets Brown-Conrady
distortion in OpenCV's coefficients (k1, k2, p1, p2, k3) and ``lens_overscan`` so the
barrel-distorted corners are rendered, not smeared. A 9 x 6-square checkerboard (8 x 5
inner corners, 30 mm squares) is shown at ``--views`` poses: tilted up to about 40 degrees,
0.3 to 0.75 m away, its centre spread over the whole frame so the corners of the image
(where distortion is strongest) are covered.

Written to ``--out``:
    view_00.png ...      the display-referred colour frames
    truth.json           image size, renderer.camera_intrinsics (as the engine reports
                         them), distortion in OpenCV order, the board's object points and
                         every view's rvec / tvec in the OpenCV camera convention.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Run from a source tree: python/ (three levels up) holds the threepp package.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import threepp as tp  # noqa: E402
from threepp.capture import write_png
from threepp.vision import targets as T

DIST = {"k1": -0.25, "k2": 0.08, "p1": 0.001, "p2": -0.0008, "k3": 0.0}


def sample_poses(n, board, K, dist, size, rng):
    """Random board poses whose corners all land inside the image with a margin."""
    W, H = size
    centre = board.object_points.mean(axis=0).astype(np.float64)
    d = [DIST["k1"], DIST["k2"], DIST["p1"], DIST["p2"], DIST["k3"]]
    poses = []
    # Aim the board centre at a 5 x 4 grid of image positions (jittered) so the views
    # cover the whole frame, then fill up randomly.
    gx, gy = np.meshgrid(np.linspace(0.22, 0.78, 5), np.linspace(0.25, 0.75, 4))
    aims = list(zip(gx.ravel(), gy.ravel()))
    tries = 0
    while len(poses) < n and tries < 20000:
        tries += 1
        ax, ay = aims[len(poses)] if len(poses) < len(aims) else rng.uniform(0.2, 0.8, 2)
        ax += rng.uniform(-0.04, 0.04)
        ay += rng.uniform(-0.04, 0.04)
        z = rng.uniform(0.3, 0.75)
        tilt = math.radians(rng.uniform(10, 40))
        axis_ang = rng.uniform(0, 2 * math.pi)
        spin = rng.uniform(-0.35, 0.35)
        # tilt about an in-plane axis, then a spin about the board normal
        R = T.rodrigues([tilt * math.cos(axis_ang), tilt * math.sin(axis_ang), 0.0]) @ T.rodrigues([0, 0, spin])
        # ray through the aim pixel (undistorted approximation), board centre at depth z. The
        # aim is a fraction of the image measured edge to edge; OpenCV's pixel i is centred on
        # i, so the aim in K's convention is half a pixel less.
        x = (ax * W - 0.5 - K["cx"]) / K["fx"]
        y = (ay * H - 0.5 - K["cy"]) / K["fy"]
        c_cam = np.array([x * z, y * z, z])
        t = c_cam - R @ centre
        rvec = T.rodrigues_inverse(R)
        # board must face the camera: its normal (-z in the object frame) towards the eye
        n_cam = R @ np.array([0, 0, -1.0])
        if np.dot(n_cam, -c_cam) <= 0.3 * np.linalg.norm(c_cam):
            continue
        uv = T.project_points(board.object_points, rvec, t, K, d)
        m = 0.04 * W
        if uv[:, 0].min() < m or uv[:, 0].max() > W - m or uv[:, 1].min() < m or uv[:, 1].max() > H - m:
            continue
        poses.append((rvec, t))
    return poses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--views", type=int, default=20)
    ap.add_argument("--size", default="960x540", help="WxH")
    ap.add_argument("--noise", action="store_true", help="enable sensor noise (electrons)")
    ap.add_argument("--no-distortion", action="store_true", help="pinhole lens (k = p = 0)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if not tp.HAS_VULKAN:
        sys.exit("this script needs a threepp build with the Vulkan renderer")
    W, H = (int(v) for v in args.size.lower().split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    canvas = tp.Canvas("calibration", width=W, height=H, headless=True, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    if args.no_distortion:
        for k in DIST:
            DIST[k] = 0.0
    else:
        renderer.set_lens_distortion("brown_conrady", k1=DIST["k1"], k2=DIST["k2"], k3=DIST["k3"],
                                     p1=DIST["p1"], p2=DIST["p2"])
        renderer.lens_overscan = 1.25
    if args.noise:
        renderer.set_sensor_noise(True, full_well=8000.0, read_noise=4.0, seed=args.seed)

    scene = tp.Scene()
    scene.background = 0x606870  # a mid-grey room; the board itself is unlit (emissive)
    cam = tp.PerspectiveCamera(50, W / H, 0.01, 50)
    cam.film_gauge = 6.3      # sensor width, mm (1/2.3")
    cam.set_focal_length(4.8)  # mm
    cam.update_projection_matrix()
    scene.add(cam)
    board = T.checkerboard(9, 6, 0.03, px_per_square=96)
    scene.add(board.mesh)

    renderer.render(scene, cam)  # intrinsics are valid after the first render
    K = renderer.camera_intrinsics
    rng = np.random.default_rng(args.seed)
    poses = sample_poses(args.views, board, K, DIST, (W, H), rng)
    views = []
    for i, (rvec, tvec) in enumerate(poses):
        T.place_object(board.mesh, cam, rvec, tvec, object_to_local=board.object_to_mesh)
        for _ in range(3):  # let the temporal resolve settle on the new pose
            renderer.render(scene, cam)
        name = f"view_{i:02d}.png"
        write_png(str(out / name), renderer.read_pixels())
        views.append({"file": name, "rvec": [float(v) for v in rvec], "tvec": [float(v) for v in tvec]})
        print(f"{name}  tilt {math.degrees(np.linalg.norm(rvec)):5.1f} deg  z {tvec[2]:.3f} m")
    truth = {
        "image_size": [W, H],
        "camera_intrinsics": {k: float(v) for k, v in K.items()},
        "film_gauge_mm": 6.3, "focal_length_mm": 4.8,
        "distortion_opencv_order": ["k1", "k2", "p1", "p2", "k3"],
        "distortion": [DIST["k1"], DIST["k2"], DIST["p1"], DIST["p2"], DIST["k3"]],
        "lens_overscan": float(renderer.lens_overscan),
        "noise": bool(args.noise),
        "pattern_size": list(board.pattern_size), "square_m": 0.03,
        "object_points": board.object_points.tolist(),
        "pose_convention": "OpenCV: X_cam = R(rvec) X_board + tvec; camera +x right, +y down, +z forward",
        "views": views,
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"wrote {len(views)} views + truth.json to {out}")


if __name__ == "__main__":
    main()
