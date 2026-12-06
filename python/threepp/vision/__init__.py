"""threepp.vision: the renderer's ground truth as machine-vision course material.

A rendered camera knows things a real one never tells you: the exact intrinsics, the exact
lens distortion, the exact pose of every object and which object every pixel belongs to.
This package turns that ground truth into the files and arrays a vision course works with,
so an exercise can compare a student's estimate with the truth instead of with another
estimate.

Submodules (import the one you need; ``import threepp`` does not load them):

``threepp.vision.targets``
    Calibration targets (checkerboard, circle grids, ChArUco / ArUco when ``cv2.aruco``
    is installed) as an image, a physically sized textured mesh and the object points
    ``cv2.calibrateCamera`` expects. Pose helpers that convert between OpenCV's camera
    convention (+Z forward, +Y down) and threepp's (-Z forward, +Y up).

``threepp.vision.labels``
    Bounding boxes and masks from the renderer's instance / class id images, and writers
    for the YOLO (Ultralytics) and COCO dataset formats.

``threepp.vision.raw``
    A simulated Bayer RAW from the rendered colour frame, a bilinear demosaic baseline,
    sRGB <-> linear and PSNR. Read its docstring for what "simulated" means here.

Everything here is plain Python + numpy. Only the parts that build meshes import the
compiled threepp core, and only the ChArUco / ArUco helpers need OpenCV.

See ``README.md`` next to this file for the conventions table (axes, pixel centres,
AOV layouts).
"""

__all__ = ["targets", "labels", "raw"]
