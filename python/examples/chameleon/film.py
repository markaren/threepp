"""The film: it looks around, walks, and the colour runs through it.

    python film.py --rough       # 960 x 540, few passes: under a minute
    python film.py               # 1920 x 1080, 16 passes a frame: about five minutes on an RTX 5080
"""
from __future__ import annotations

import argparse
import subprocess
import time

import numpy as np

import stills                             # noqa: F401  (sets the path to threepp)
import rig
from chameleon import Chameleon
from life import Life, ease, walk
from stills import OUT, Camera
from stage import branch
from threepp.lesson.media import ffmpeg_exe

# start, end, camera at the start and at the end: azimuth, elevation, look-at from the animal, width, distance, lens
SHOTS = (
    (0.0, 4.0, (70, 3, (1.70, 1.21, 0.30), 1.15, 5.0, 0.030), (56, 6, (1.66, 1.13, 0.22), 1.95, 5.6, 0.040)),
    (4.0, 12.0, (78, 5, (-0.05, 0.58, 0.0), 6.1, 9.5, 0.060), (62, 8, (0.12, 0.60, 0.0), 5.8, 9.5, 0.065)),
    (12.0, 17.0, (56, 8, (1.02, 0.82, 0.05), 3.6, 7.5, 0.055), (72, 6, (-0.10, 0.58, 0.0), 6.0, 9.5, 0.065)),
)
LENGTH = SHOTS[-1][1]


def state(t):
    cycle, going = walk(t, 4.0, 11.6)
    return cycle, going


def mood(c, t):
    """Calm until the last shot; then fire runs down it from the head."""
    c.skin.wave("calm", "fire", np.clip((t - 12.8) / 3.2, 0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rough", action="store_true")
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", dest="t1", type=float, default=LENGTH)
    a = ap.parse_args()
    w, h, fps, samples = (960, 540, 30, 5) if a.rough else (1920, 1080, 30, 16)
    cam = Camera(w, h, 2048 if a.rough else 4096)
    c = Chameleon(cam.scene, 0.0042)
    life = Life()
    OUT.mkdir(exist_ok=True)
    out = OUT / ("rough.mp4" if a.rough else "chameleon.mp4")
    ff = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-crf", "20" if a.rough else "15", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)
    began, n = time.time(), 0
    for k in range(int(round(a.t0 * fps)), int(round(a.t1 * fps))):
        t = k / fps
        s0, s1, A, B = next(s for s in SHOTS if t < s[1] or s is SHOTS[-1])
        u = ease((t - s0) / (s1 - s0)) * 0.6 + 0.4 * (t - s0) / (s1 - s0)
        az, el, width, dist, lens = (A[i] + (B[i] - A[i]) * u for i in (0, 1, 3, 4, 5))
        at = np.array(A[2]) + (np.array(B[2]) - A[2]) * u
        # the camera follows the walk, not its rocking
        cyc = state(t)[0]
        x = rig.STRIDE * cyc
        mood(c, t)

        def step(i, m):
            s = t + 0.5 * (i + 0.5) / m / fps                  # half the frame open: moving feet blur
            c.pose(life.pose(s, *state(s)), branch)

        img = cam.shoot(at + (0, rig.STAND - 0.10, 0) + branch(x)[0], az, el, width, dist, lens, samples, step=step)
        ff.stdin.write(img.tobytes())
        n += 1
    ff.stdin.close()
    ff.wait()
    print(f"{out}: {n} frames in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
