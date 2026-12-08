"""From a perfect render to a camera frame: lens, vignetting, colour fringes, noise, mosaic,
rolling shutter.

A renderer draws a perfect pinhole image: straight lines stay straight, the corners are as
bright as the centre, red, green and blue land on the same pixel and every row is exposed
at the same instant. A real camera does none of that. This example adds the camera's
defects one at a time to the same bench scene (a checkerboard on a wall, four coloured
spheres, a cube, a sun and a sky light, seen through a 23.5 mm-wide sensor behind an
18 mm lens) so you can see what each one does to the picture.

    python camera_realism.py --all --out out

    --sheet     camera_realism_sheet.png: a 2 x 3 grid, each panel adds one effect to the
                previous one: ideal pinhole, + barrel lens distortion, + vignetting,
                + lateral chromatic aberration, + sensor noise at ISO 3200, and the Bayer
                mosaic of that frame demosaiced with the bilinear baseline (an enlarged crop).
    --demosaic  camera_realism_demosaic.png: a zone plate and a Siemens star as ground truth,
                their RGGB mosaic, the bilinear demosaic and the error; prints the PSNR.
                Pure numpy, no renderer needed.
    --film      camera_realism_rolling_shutter.mp4: global shutter (left) against rolling
                shutter (right, readout = one frame) of the same motion: a pole sweeping
                across the wall and a spinning propeller. No text in the video.

The renderer calls used, in order of the sheet:

    renderer.set_lens_distortion("brown_conrady", k1=-0.2, k2=0.03)
    renderer.lens_overscan = 1.2
    renderer.set_vignetting(natural=1.0, mechanical=0.4, radius=0.6)
    renderer.set_chromatic_aberration(red=0.003, blue=-0.003)
    renderer.set_camera_exposure(16, 1 / 125, 3200); renderer.set_sensor_noise(True, ...)
    renderer.set_rolling_shutter(readout=1.0)

``--backend auto|vulkan|gl`` picks the renderer (auto = Vulkan when the build and the machine
have it, else OpenGL). The sheet runs on both: GL applies the same lens, vignetting,
aberration and noise maths. GL has no physical camera, so there the ISO 3200 of the noise
panel is reproduced by a full well 32 times smaller (the same electrons per level). The film
needs Vulkan: the rolling shutter gathers along motion vectors, which GL does not render.
Needs numpy and Pillow; the film needs ffmpeg (``pip install imageio-ffmpeg``).
"""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Run from a source tree: python/ (three levels up) holds the threepp package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import threepp as tp  # noqa: E402
from threepp.vision import raw  # noqa: E402
from threepp.vision import targets as T  # noqa: E402

FPS = 30


# ── scene ─────────────────────────────────────────────────────────────────────

def _mat(color, rough=0.5, metal=0.0):
    m = tp.MeshStandardMaterial()
    m.color = tp.Color(*color)
    m.roughness = rough
    m.metalness = metal
    return m


class Bench:
    """The bench scene plus the two moving props of the film (hidden unless asked for)."""

    def __init__(self, aspect):
        s = self.scene = tp.Scene()
        s.background = tp.Color(0.62, 0.74, 0.88)

        sun = tp.DirectionalLight(tp.Color(1.0, 0.95, 0.86), 3.8)
        sun.position.set(-3.5, 6.0, 4.5)
        s.add(sun)
        s.add(tp.HemisphereLight(tp.Color(0.62, 0.72, 0.9), tp.Color(0.32, 0.27, 0.22), 0.75))

        ground = tp.Mesh(tp.PlaneGeometry(40, 40), _mat((0.34, 0.31, 0.27), 0.9))
        ground.rotation.x = -math.pi / 2
        s.add(ground)

        # A plastered wall with a calibration checkerboard on a dark backing plate.
        wall = tp.Mesh(tp.BoxGeometry(14, 4.5, 0.2), _mat((0.72, 0.7, 0.66), 0.95))
        wall.position.set(0, 2.25, -3.2)
        s.add(wall)
        self.board = T.checkerboard(11, 7, 0.2, px_per_square=64)
        bw, bh = self.board.size_m
        plate = tp.Mesh(tp.BoxGeometry(bw + 0.08, bh + 0.08, 0.03), _mat((0.12, 0.12, 0.13), 0.6))
        plate.position.set(0, 1.45, -3.085)
        s.add(plate)
        b = self.board.mesh
        b.position.set(0, 1.45, -3.065)
        s.add(b)

        for k, c in enumerate([(0.85, 0.1, 0.08), (0.1, 0.62, 0.2), (0.12, 0.3, 0.85), (0.95, 0.75, 0.08)]):
            sp = tp.Mesh(tp.SphereGeometry(0.26, 48, 24), _mat(c, 0.3))
            sp.position.set(-1.35 + k * 0.9, 0.26, -1.7 + 0.12 * (k % 2))
            s.add(sp)
        cube = tp.Mesh(tp.BoxGeometry(0.42, 0.42, 0.42), _mat((0.86, 0.5, 0.18), 0.55))
        cube.position.set(1.95, 0.21, -1.0)
        cube.rotation.y = 0.55
        s.add(cube)

        # Film props: a tall pole that sweeps in front of the wall, and a three-bladed
        # propeller on a stand nearer the camera.
        self.pole = tp.Mesh(tp.BoxGeometry(0.12, 2.6, 0.12), _mat((0.2, 0.27, 0.38), 0.4))
        self.pole.position.set(-5, 1.3, -2.3)
        self.prop = tp.Group()
        hub = tp.Mesh(tp.CylinderGeometry(0.045, 0.045, 0.06, 32), _mat((0.75, 0.75, 0.78), 0.25, 1.0))
        hub.rotation.x = math.pi / 2
        self.prop.add(hub)
        for k in range(3):
            arm = tp.Group()
            blade = tp.Mesh(tp.BoxGeometry(0.34, 0.05, 0.012), _mat((0.08, 0.08, 0.09), 0.4))
            blade.position.x = 0.2
            arm.add(blade)
            arm.rotation.z = k * 2 * math.pi / 3
            self.prop.add(arm)
        self.prop.position.set(1.05, 1.15, -0.2)
        self.stand = tp.Mesh(tp.CylinderGeometry(0.02, 0.02, 1.12, 16), _mat((0.3, 0.3, 0.32), 0.4, 1.0))
        self.stand.position.set(1.05, 0.56, -0.24)

        cam = self.cam = tp.PerspectiveCamera(50, aspect, 0.05, 100)
        cam.film_gauge = 23.5     # sensor width, mm (APS-C)
        cam.set_focal_length(18)  # mm
        cam.position.set(0, 1.15, 2.0)
        cam.look_at(0, 1.0, -3)
        cam.update_projection_matrix()

    def show_props(self):
        for o in (self.pole, self.prop, self.stand):
            self.scene.add(o)

    def pose(self, t):
        """Deterministic motion at time t (s): the pole crosses the frame left to right every
        3 s (about 15 px per frame at 960 px wide); the propeller turns 0.75 rev/s (blade
        tips about 19 px per frame)."""
        u = (t % 3.0) / 3.0
        self.pole.position.x = -4.0 + 8.0 * u
        self.prop.rotation.z = -2 * math.pi * 0.75 * t


def make_renderer(w, h, backend="auto"):
    """(renderer, canvas, backend name): auto = Vulkan when available, else OpenGL."""
    canvas = tp.Canvas("camera_realism", width=w, height=h, headless=True, vsync=False)
    if backend == "gl" or not tp.HAS_VULKAN:
        if backend == "vulkan":
            sys.exit("--backend vulkan: this threepp build has no Vulkan renderer")
        return _gl_renderer(canvas), canvas, "gl"
    try:
        r = tp.VulkanRenderer(canvas)
    except Exception as e:  # no Vulkan GPU on this machine
        if backend == "vulkan":
            sys.exit(f"--backend vulkan: no Vulkan renderer here ({e})")
        print(f"no Vulkan renderer here ({e}); using OpenGL")
        return _gl_renderer(canvas), canvas, "gl"
    r.render_scale = 1.0
    r.dlss = False
    r.fsr = False
    r.auto_exposure = False
    r.gbuffer_msaa = 2
    r.sun_angular_radius = 0.3
    r.set_flush_frames(1)
    return r, canvas, "vulkan"


def _gl_renderer(canvas):
    r = tp.GLRenderer(canvas)
    r.tone_mapping = tp.ToneMapping.ACESFilmic  # the sun would clip without a curve
    return r


# ── image helpers ─────────────────────────────────────────────────────────────

def _font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    f = _font(max(12, img.shape[0] // 26))
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    pad = 5
    d.rectangle([6, 6, 6 + x1 - x0 + 2 * pad, 6 + y1 + 2 * pad - 2], fill=(0, 0, 0, 150))
    d.text((6 + pad - x0, 6 + pad - 1), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def grid(tiles, cols, gap=4):
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3), 255, np.uint8)
    for k, t in enumerate(tiles):
        y, x = (k // cols) * (h + gap), (k % cols) * (w + gap)
        out[y:y + h, x:x + w] = t[:h, :w]
    return out


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def mosaic_view(mos, pattern, bits):
    """A mosaic shown as what each photosite saw: its value in its own filter colour."""
    v = mos.astype(np.float64) / ((1 << bits) - 1)
    ch = raw.bayer_masks(mos.shape, pattern)
    out = np.zeros(mos.shape + (3,))
    np.put_along_axis(out, ch[:, :, None], v[:, :, None], axis=2)
    return out


# ── --sheet ───────────────────────────────────────────────────────────────────

def _is_gl(r):
    return isinstance(r, tp.GLRenderer)


def still(r, bench, frames=12):
    if _is_gl(r):
        frames = 1  # no temporal resolve to settle
    else:
        r.reset_temporal_history()
    for _ in range(frames):  # settle the temporal resolve on a still scene
        r.render(bench.scene, bench.cam)
    return np.array(np.asarray(r.read_pixels())[..., :3], copy=True)


def edge_crop(img, cw, ch):
    """The cw x ch window with the most edge detail (away from the border)."""
    g = img[..., 1].astype(np.float64)
    e = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]
    H, W = e.shape
    s = np.pad(e, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win = s[ch:, cw:] - s[:-ch, cw:] - s[ch:, :-cw] + s[:-ch, :-cw]
    m = H // 8
    win[:m], win[-m:], win[:, :m], win[:, -m:] = 0, 0, 0, 0
    y, x = np.unravel_index(np.argmax(win), win.shape)
    return int(x), int(y)


def make_sheet(r, w, h, out):
    bench = Bench(w / h)
    panels = []
    panels.append(label(still(r, bench), "ideal"))
    r.set_lens_distortion("brown_conrady", k1=-0.2, k2=0.03)
    r.lens_overscan = 1.2
    panels.append(label(still(r, bench), "+ lens"))
    r.set_vignetting(True, natural=1.0, mechanical=0.4, radius=0.6)
    panels.append(label(still(r, bench), "+ vignetting"))
    r.set_chromatic_aberration(True, red=0.003, blue=-0.003)
    panels.append(label(still(r, bench), "+ chromatic aberration"))
    if _is_gl(r):
        # No physical camera on GL (ISO gain 1): a full well 32 x smaller holds the
        # same electrons per level as ISO 3200's gain of 32 does on Vulkan.
        r.set_sensor_noise(True, full_well=12000.0 / 32.0, read_noise=3.0, seed=3)
    else:
        r.set_camera_exposure(16, 1 / 125, 3200)  # ISO 3200: the gain that scales the noise
        r.set_sensor_noise(True, full_well=12000.0, read_noise=3.0, seed=3)
    noisy = still(r, bench)
    panels.append(label(noisy, "+ sensor noise, iso 3200"))

    mos = raw.bayer_mosaic(noisy, "RGGB", bits=12)
    dem = to_u8(raw.linear_to_srgb(raw.demosaic_bilinear(mos, "RGGB", bits=12)))
    zoom = 8
    cw, ch = w // zoom, h // zoom
    x, y = edge_crop(noisy, cw, ch)
    crop = np.asarray(Image.fromarray(dem[y:y + ch, x:x + cw]).resize((cw * zoom, ch * zoom), Image.NEAREST))
    panels.append(label(crop, f"bayer rggb 12 bit + bilinear demosaic, {zoom}x"))

    for fn in (lambda: r.set_sensor_noise(False), lambda: r.set_chromatic_aberration(False),
               lambda: r.set_vignetting(False), lambda: r.set_lens_distortion("none")):
        fn()
    r.lens_overscan = 1.0
    path = os.path.join(out, "camera_realism_sheet_gl.png" if _is_gl(r) else "camera_realism_sheet.png")
    Image.fromarray(grid(panels, 3)).save(path)
    print(f"wrote {path}  (crop at x={x}, y={y}, {cw}x{ch} px)")


# ── --demosaic ────────────────────────────────────────────────────────────────

def make_demosaic(out, size=384):
    rows = []
    for name, img in (("zone plate", raw.zone_plate(size, k=0.75 * math.pi / size)), ("siemens star", raw.siemens_star(size, 48))):
        mos = raw.bayer_mosaic(img, "RGGB", bits=12, linear=False)
        dem = raw.demosaic_bilinear(mos, "RGGB", bits=12)
        err = np.abs(dem - img)
        print(f"{name:13s} bilinear demosaic PSNR {raw.psnr(img, dem):6.2f} dB "
              f"(R {raw.psnr(img[..., 0], dem[..., 0]):.2f}, G {raw.psnr(img[..., 1], dem[..., 1]):.2f}, "
              f"B {raw.psnr(img[..., 2], dem[..., 2]):.2f})")
        rows += [to_u8(img), to_u8(mosaic_view(mos, "RGGB", 12)), to_u8(dem), to_u8(np.clip(err * 2, 0, 1))]
    path = os.path.join(out, "camera_realism_demosaic.png")
    Image.fromarray(grid(rows, 4)).save(path)
    print(f"wrote {path}  (columns: truth, RGGB mosaic, bilinear demosaic, |error| x2)")


# ── --film ────────────────────────────────────────────────────────────────────

def make_film(r, w, h, seconds, out):
    from threepp.lesson.media import Film

    bench = Bench(w / h)
    bench.show_props()
    # No temporal anti-aliasing: a camera has none, and its history would leave ghost
    # copies of the moving props. The G-buffer MSAA still smooths the edges.
    r.set_view_taa(0, False)
    r.gbuffer_msaa = 4
    n = int(round(seconds * FPS))
    warm = 10
    halves = []
    for k, rolling in enumerate((False, True)):
        r.set_rolling_shutter(rolling, readout=1.0)
        r.reset_temporal_history()
        frames = np.empty((n, h, w, 3), np.uint8)
        for f in range(-warm, n):
            t = f / FPS
            bench.pose(t)
            # The renderer clock must only move forward: each pass gets its own epoch.
            r.sim_time = 1000.0 * (k + 1) + t
            r.render(bench.scene, bench.cam)
            if f >= 0:
                frames[f] = np.asarray(r.read_pixels())[..., :3]
        halves.append(frames)
        print(f"{'rolling' if rolling else 'global'} shutter pass: {n} frames")
    r.set_rolling_shutter(False)
    r.sim_time = None

    gap = 4
    W = 2 * w + gap
    path = os.path.join(out, "camera_realism_rolling_shutter.mp4")
    with Film(path, W, h, fps=FPS, crf=16) as film:
        side = np.zeros((h, W, 3), np.uint8)
        for f in range(n):
            side[:, :w] = halves[0][f]
            side[:, w + gap:] = halves[1][f]
            film.write(side)
    print(f"wrote {path}  ({W}x{h}, {n} frames, {FPS} fps)")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_size(s):
    w, h = (int(v) for v in s.lower().split("x"))
    return w, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", action="store_true", help="the 2 x 3 'perfect render to camera frame' sheet")
    ap.add_argument("--demosaic", action="store_true", help="zone plate + Siemens star demosaic sheet")
    ap.add_argument("--film", action="store_true", help="global vs rolling shutter, side by side")
    ap.add_argument("--all", action="store_true", help="all three")
    ap.add_argument("--out", default="out", help="output folder (default ./out)")
    ap.add_argument("--size", default=None,
                    help="WxH: sheet panel size (default 640x400) or film half size (default 960x540)")
    ap.add_argument("--seconds", type=float, default=8.0, help="film length (default 8)")
    ap.add_argument("--backend", choices=("auto", "vulkan", "gl"), default="auto",
                    help="renderer: auto = Vulkan when available, else OpenGL (the film needs Vulkan)")
    args = ap.parse_args()
    if args.all:
        args.sheet = args.demosaic = args.film = True
    if not (args.sheet or args.demosaic or args.film):
        ap.error("choose --sheet, --demosaic, --film or --all")
    os.makedirs(args.out, exist_ok=True)

    if args.demosaic:
        make_demosaic(args.out)
    if not (args.sheet or args.film):
        return
    film_backend_ok = args.backend != "gl" and tp.HAS_VULKAN
    if args.film and not film_backend_ok:
        print("--film skipped: the rolling shutter needs the Vulkan renderer (it gathers along "
              "motion vectors, which the OpenGL renderer does not produce)")
        args.film = False
    if args.sheet:
        size = parse_size(args.size or "640x400")
        r, canvas, backend = make_renderer(*size, args.backend)
        print(f"renderer: {backend}")
        make_sheet(r, *size, args.out)
        if args.film:
            # One headless renderer per process, sized once: the film gets its own process.
            cmd = [sys.executable, os.path.abspath(__file__), "--film", "--out", args.out,
                   "--seconds", str(args.seconds), "--backend", "vulkan"] +                   (["--size", args.size] if args.size else [])
            sys.exit(subprocess.call(cmd))
    elif args.film:
        size = parse_size(args.size or "960x540")
        r, canvas, backend = make_renderer(*size, "vulkan")
        make_film(r, *size, args.seconds, args.out)


if __name__ == "__main__":
    main()
