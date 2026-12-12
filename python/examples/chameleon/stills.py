"""Stills of the posed chameleon on its branch (headless), each from many passes for soft light and depth of field.

    python stills.py --views hero,face                          # into out/
    python stills.py --views hero --mood fire --wave 0.56       # caught changing colour
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # python/ (threepp)
import threepp as tp  # noqa: E402

import rig  # noqa: E402
import skin  # noqa: E402
from chameleon import Chameleon  # noqa: E402
from stage import Stage, branch, toward  # noqa: E402

OUT = HERE / "out"
# azimuth from the snout toward its left, elevation, look-at (relative to the animal), picture width, distance, lens radius
VIEWS = {
    "hero": (66, 7, (0.05, 0.62, 0.0), 5.6, 9.5, 0.075), "side": (90, 4, (-0.45, 0.62, 0.0), 6.2, 10.0, 0.05),
    "face": (52, 9, (1.62, 1.02, 0.12), 2.1, 6.0, 0.050), "front": (14, 8, (1.4, 0.75, 0.0), 2.8, 7.0, 0.06),
    "feet": (70, 12, (0.72, 0.22, 0.2), 1.5, 6.0, 0.03), "rear": (128, 14, (-0.9, 0.55, 0.1), 4.6, 9.0, 0.05),
    "hip": (80, 12, (-0.85, 0.50, 0.3), 1.9, 6.0, 0.02), "step": (72, 10, (0.80, 0.20, 0.3), 1.5, 6.0, 0.02),
    "under": (74, -32, (-0.05, 0.10, 0.0), 3.6, 9.0, 0.02), "above": (18, 42, (0.75, 0.20, 0.0), 2.6, 8.0, 0.02),
    "eye": (74, 4, (1.74, 1.10, 0.35), 0.95, 5.0, 0.03),
}
REST = dict( pitch=2.0, head=(9.0, -2.0, 0.0), gaze=((24, 4), (30, 10)), breath=0.2)


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


LIN = skin.to_linear(np.arange(256) / 255.0).astype(np.float32)


class Camera:
    """Averages passes: each moves the eye a little across its lens, the lights across their size, the pixel grid a bit."""

    def __init__(self, w, h, shadow=4096):
        self.w, self.h = w, h
        self.canvas = tp.Canvas("chameleon", width=w, height=h, headless=True, antialiasing=4)
        self.r = tp.GLRenderer(self.canvas)
        self.r.shadow_map_enabled = True
        self.r.tone_mapping = tp.ToneMapping.ACESFilmic
        self.r.tone_mapping_exposure = 1.0
        self.scene = tp.Scene()
        self.stage = Stage(self.scene, shadow)

    def shoot(self, at, az, el, width, dist, lens, samples, reach=None, step=None):
        at = np.asarray(at, float)
        cam = tp.PerspectiveCamera(math.degrees(2 * math.atan(width * self.h / self.w / 2 / dist)), self.w / self.h, 0.5, 200.0)
        d = toward(az, el)
        right = np.cross((0, 1, 0), d)
        right /= np.linalg.norm(right)
        up = np.cross(d, right)
        acc = np.zeros((self.h, self.w, 3), np.float32)
        for i in range(samples):
            if step:
                step(i, samples)
            u = [(halton(i + 1 + 23 * k, 2), halton(i + 1 + 23 * k, 3)) for k in range(3)]
            self.stage.light(at, reach or max(width * 0.62, 1.0), u if samples > 1 else None)
            a, b = lens * math.sqrt(halton(i + 1, 11)), 2 * math.pi * halton(i + 1, 13)
            cam.position.set(*[float(x) for x in at + d * dist + right * a * math.cos(b) + up * a * math.sin(b)])
            cam.look_at(*[float(x) for x in at])
            cam.set_view_offset(self.w * 8, self.h * 8, (halton(i + 1, 5) - 0.5) * 8, (halton(i + 1, 7) - 0.5) * 8, self.w * 8, self.h * 8)
            self.r.render(self.scene, cam)
            acc += LIN[self.r.read_pixels()[:self.h, :self.w, :3]]
        img = (skin.to_srgb(acc / samples) * 255 + 0.5).astype(np.uint8)
        dead = int((img.max((1, 2)) == 0).sum())
        if dead:
            print(f"note: {dead} black rows")
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="hero")
    ap.add_argument("--tag", default="p")
    ap.add_argument("--mood", default="calm")
    ap.add_argument("--wave", type=float, default=None, help="0..1: calm turning to --mood from the head down")
    ap.add_argument("--cycle", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--voxel", type=float, default=0.0042)
    ap.add_argument("--size", default="1600x900")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cam = Camera(*map(int, a.size.split("x")))
    c = Chameleon(cam.scene, a.voxel, a.mood if a.wave is None else "calm")
    if a.wave is not None:
        c.skin.wave("calm", a.mood, a.wave)
    c.pose(rig.Pose(x=rig.STRIDE * a.cycle, feet=rig.feet_at(a.cycle), **REST), branch)
    for name in a.views.split(","):
        az, el, at, width, dist, lens = VIEWS[name]
        img = cam.shoot(np.array(at) + (0, rig.STAND - 0.10, 0) + branch(rig.STRIDE * a.cycle)[0], az, el, width, dist, lens, a.samples)
        Image.fromarray(img).save(OUT / f"{a.tag}_{name}.png")
        print("wrote", OUT / f"{a.tag}_{name}.png", flush=True)


if __name__ == "__main__":
    main()
