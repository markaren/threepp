"""The film: one voyage, seen from eight places.

    python film.py                     # out/longship.mp4, 1920 x 1080 at 60
    python film.py --rough             # half the size, 30 a second
    python film.py --stills            # out/still_*.png instead
    python film.py --only 3,4          # some of the shots
    python film.py --mbit 9            # a smaller file

One run of the sea, the ship and the spray; the shots are taken from it as they come and put in their order after.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))            # python/ (threepp)
import numpy as np  # noqa: E402

from PIL import Image  # noqa: E402

import threepp as tp  # noqa: E402
from longship import EXPOSURE, World  # noqa: E402
from threepp.lesson.media import Film, ffmpeg_exe  # noqa: E402


def ease(u):
    return u * u * (3 - 2 * u)


class Boat:
    """A camera in a boat or an aircraft that keeps company with her: it has her course but not her tossing."""
    def __init__(self, eye0, eye1, aim0, aim1, fov0, fov1=None, clear=1.6, sway=0.10):
        self.p = [np.array(v, float) for v in (eye0, eye1, aim0, aim1)]
        self.fov = (fov0, fov1 or fov0)
        self.clear, self.sway = clear, sway
        self.base = self.y = None

    def __call__(self, w, u, dt):
        v = w.v
        here = v.course()
        if self.base is None:
            self.base, self.way, self.was = here.copy(), v.speed * np.array([math.sin(v.yaw), 0.0, math.cos(v.yaw)]), here
        # After her place and her way, a second behind.
        self.way += ((here - self.was) / max(dt, 1e-4) - self.way) * (1 - math.exp(-dt / 1.6))
        self.was = here
        self.base += self.way * dt
        self.base += (here - self.base) * (1 - math.exp(-dt / 1.1))
        yaw = math.pi / 2 - w.v.heading
        port, ahead = np.array([math.cos(yaw), 0, -math.sin(yaw)]), np.array([math.sin(yaw), 0, math.cos(yaw)])
        k = ease(min(max(u, 0.0), 1.0)) * 0.35 + 0.65 * min(max(u, 0.0), 1.0)
        e, a = self.p[0] * (1 - k) + self.p[1] * k, self.p[2] * (1 - k) + self.p[3] * k
        t = w.t
        s = self.sway
        e = e + s * np.array([math.sin(0.61 * t + 1.0), 0.8 * math.sin(0.83 * t), math.sin(0.47 * t + 2.0)])
        a = a + 0.5 * s * np.array([math.sin(0.53 * t + 3.0), math.sin(0.71 * t + 1.0), 0])
        eye, aim = self.base + port * e[0] + ahead * e[2], self.base + port * a[0] + ahead * a[2]
        eye[1], aim[1] = e[1], a[1]
        # Over the crests, lifted as one is coming.
        sea = np.asarray(w.ocean.sample_heights(np.array([eye[0], eye[0] + 1.5 * self.way[0]], np.float32), np.array([eye[2], eye[2] + 1.5 * self.way[2]], np.float32)))
        want = max(eye[1], float(sea.max()) + self.clear)
        self.y = want if self.y is None else self.y + (want - self.y) * (1 - math.exp(-dt / (0.30 if want > self.y else 1.1)))
        aim[1] += 0.45 * (self.y - eye[1])
        eye[1] = self.y
        return eye, aim, np.array([0, 1.0, 0]), self.fov[0] + (self.fov[1] - self.fov[0]) * k


class Aboard:
    """A camera aboard: it goes where she goes, its head a little steadier than her deck."""
    def __init__(self, eye, aim, fov, level=0.4):
        self.eye, self.aim, self.fov, self.level = eye, aim, fov, level

    def __call__(self, w, u, dt):
        up = w.v.basis()[:, 1] * (1 - self.level) + np.array([0, self.level, 0])
        return w.v.world(list(self.eye)), w.v.world(list(self.aim)), up, self.fov


class Beside:
    """A camera that flies with the eagle. Offsets are from her: to port, up and ahead of the ship, in metres."""
    def __init__(self, eye0, eye1, aim0, aim1, fov0, fov1):
        self.p, self.fov, self.at = [np.array(v, float) for v in (eye0, eye1, aim0, aim1)], (fov0, fov1), None

    def __call__(self, w, u, dt):
        a = math.pi / 2 - w.v.heading
        port, ahead = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
        # (a little behind her in all she does: she moves in the picture, not the world behind her)
        if self.at is None:
            self.at, self.way = w.eagle.at.copy(), w.eagle.way.copy()
        self.way += (w.eagle.way - self.way) * (1 - math.exp(-dt / 0.6))
        self.at += self.way * dt
        self.at += (w.eagle.at - self.at) * (1 - math.exp(-dt / 0.7))
        k = ease(min(max(u, 0.0), 1.0))
        e, f = self.p[0] * (1 - k) + self.p[1] * k, self.p[2] * (1 - k) + self.p[3] * k
        put = lambda q: self.at + port * q[0] + np.array([0, q[1], 0]) + ahead * q[2]
        return put(e), put(f), np.array([0, 1.0, 0]), self.fov[0] + (self.fov[1] - self.fov[0]) * k


# In the order they are seen: when (the voyage's clock, s), for how long, from where. Offsets are to port, up and ahead
# of her, in metres. Last, how far the lens is opened: a little more where it is dark, a little less into the light, or
# the cuts flash.
SHOTS = [
    (6.9, 5.4, Beside((3.9, -0.4, 2.2), (5.6, 2.0, 3.7), (-0.4, 0.2, 0.1), (-2.0, -1.7, -1.2), 34, 46), 1.18),  # the eagle, and then the ship under her
    (13.4, 4.6, Boat((78, 20, -30), (54, 12, -6), (-26, 6, 10), (-10, 5, 4), 40, 38, sway=0.3), 0.93),  # the lee shore, and her under it
    (43.4, 4.9, Boat((24, 3.6, 5), (23, 3.6, 1), (-2, 4.2, 0), (-2, 4.2, 0), 42), 1.00),  # to windward, low: a sea breaks on her bow
    (66.7, 4.1, Aboard((1.25, 3.2, -9.3), (-0.35, 3.1, 6.0), 62), 1.07),  # at the helm as one comes aboard
    (52.1, 4.6, Boat((15, 5.0, 17), (15, 5.0, 12), (-1, 2.4, 2), (-1, 2.4, 1), 50), 1.00),  # off her weather bow: thrown aside
    (73.2, 4.6, Boat((-25, 4.5, -5), (-24, 4.3, 0), (6, 4.6, 3.5), (6, 4.6, 4.5), 38), 0.80),  # the light behind her
    (83.6, 4.4, Boat((-12.5, 3.0, 24.0), (-14, 3.0, 22), (0.2, 4.0, 4), (-0.5, 4.0, 4), 42), 0.88),  # off her lee bow, the blow beyond her
    (99.6, 5.8, Boat((13, 7, -28), (34, 19, -48), (-3, 3.5, 8), (-8, 4, 24), 42, 40, sway=0.3), 1.00),  # astern: away she goes
]


def join(parts, out, mbit):
    """The shots end to end in one file, at `mbit` (two passes), or 0: as good as they are."""
    exe = ffmpeg_exe()
    names = os.path.join(os.path.dirname(out), "shots.txt")
    with open(names, "w") as f:
        f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    head = [exe, "-y", "-loglevel", "error", "-f", "concat", "-i", names, "-c:v", "libx264", "-preset", "slow", "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    if mbit:
        log = ["-b:v", f"{mbit}M", "-maxrate", f"{1.8 * mbit}M", "-bufsize", f"{3 * mbit}M", "-passlogfile", os.path.join(os.path.dirname(out), "pass")]
        subprocess.run(head + log + ["-pass", "1", "-an", "-f", "null", os.devnull], check=True)
        subprocess.run(head + log + ["-pass", "2", "-movflags", "+faststart", out], check=True)
    else:
        subprocess.run(head + ["-crf", "16", "-movflags", "+faststart", out], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rough", action="store_true")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--mbit", type=float, default=0.0, help="the film's rate; 0: as good as it gets")
    a = ap.parse_args()
    W, H, fps = (960, 540, 30) if a.rough else (1920, 1080, 60)
    os.makedirs(a.out, exist_ok=True)
    canvas = tp.Canvas("longship", width=W, height=H, vsync=False, headless=True)
    r = tp.VulkanRenderer(canvas)
    r.set_flush_frames(1)
    w = World(r)
    cam = tp.PerspectiveCamera(40, W / H, 0.05, 60000)
    dt = 1 / 60
    every = 60 // fps
    shots = sorted((s[0], i, s[1], s[2], s[3]) for i, s in enumerate(SHOTS, 1) if not a.only or str(i) in a.only.split(","))
    film = None

    def look(eye, aim, up, fov):
        cam.position.set(*map(float, eye))
        cam.up = tp.Vector3(*map(float, up))
        cam.look_at(tp.Vector3(*map(float, aim)))
        if abs(cam.fov - fov) > 1e-6:
            cam.fov = float(fov)
            cam.update_projection_matrix()

    part = lambda i: os.path.join(a.out, f"shot_{i}.mp4")
    try:
        for t0, i, long_, path, stop in shots:
            r.tone_mapping_exposure = stop * EXPOSURE
            film = None if a.stills else Film(part(i), W, H, fps=fps, crf=10, preset="veryfast")
            n, end = 0, int(round(long_ * 60))
            while n < end:
                w.step(dt)
                n = int(round((w.t - t0) * 60))
                look(*path(w, n / end, dt))
                w.render(cam)
                if n < 0 or n >= end:
                    continue
                if film and n % every == 0:
                    film.write(r.read_pixels())
                if a.stills and n in (int(0.2 * end), int(0.4 * end), int(0.6 * end), int(0.8 * end)):
                    Image.fromarray(np.asarray(r.read_pixels())).save(os.path.join(a.out, f"still_{i}_{n:03d}.png"))
            if film:
                film.close()
                film = None
            print(f"shot {i}: to {w.t:.1f} s, {r.spray_parcels(w.spray)} parcels, GPU {dict(r.frame_timings)['gpu_total_ms']:.1f} ms", flush=True)
    finally:
        if film:
            film.abort()
        canvas.close()
    if not a.stills:
        out = os.path.join(a.out, "rough.mp4" if a.rough else "longship.mp4")
        join([part(i) for i in sorted(s[1] for s in shots)], out, a.mbit)
        print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
