"""The sea eagle that keeps her company: the white-tailed eagle of scripts/eagle, hanging on the gale beside the ship.

She holds her place by giving way to the wind as fast as it carries her: a bird in this hardly beats her wings. She goes
slowly round the ship, high over the rigging where she has to cross it, banks into her turns, and takes a few beats every
ten seconds or so to make up what the gusts took. The model is built once (twenty seconds) into assets/built.
"""
import math
import os
import subprocess
import sys

import numpy as np

import threepp as tp

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "assets", "built", "eagle.glb")
BUILDER = os.path.join(HERE, "..", "..", "..", "scripts", "eagle", "build.py")


def load(scene, log=print):
    if not os.path.exists(FILE) and os.path.exists(BUILDER):
        log("building the eagle: twenty seconds, once")
        got = subprocess.run([sys.executable, BUILDER, "--out", os.path.dirname(FILE)], capture_output=True, text=True)
        if got.returncode:
            log("no eagle (scripts/eagle/build.py needs numpy, scipy and pillow): " + (got.stderr.strip().splitlines() or ["?"])[-1])
    return Eagle(scene) if os.path.exists(FILE) else None


class Eagle:
    def __init__(self, scene):
        got = tp.GLTFLoader().load(FILE)
        self.node = got.scene

        def ready(o):
            if isinstance(o, tp.Mesh):
                o.frustum_culled = False              # (its bounds do not follow the wings)
                o.cast_shadow = o.receive_shadow = True
        self.node.traverse(ready)
        self.mixer = tp.AnimationMixer(self.node)
        clips = {c.name: c for c in got.animations}
        self.glide, self.flap = (self.mixer.clip_action(clips[n]) for n in ("Glide", "Flap"))
        self.glide.play()
        self.flap.play()
        self.base = self.was = None
        self.at, self.way, self.bank, self.rise, self.base_step = np.zeros(3), np.zeros(3), 0.0, 0.0, np.zeros(3)
        scene.add(self.node)

    @staticmethod
    def place(t):
        """Where she is of the ship's middle: to port, up, ahead (m)."""
        x = 13.0 * math.cos(2 * math.pi * (t - 10) / 97)
        z = 8.0 + 6.0 * math.sin(2 * math.pi * (t - 10) / 61)
        over = math.exp(-(x * x + z * z) / 81)        # the rigging, to be kept clear of
        return np.array([x + 0.5 * math.sin(0.83 * t), 9.5 + 5.5 * over + 0.7 * math.sin(0.61 * t) + 0.25 * math.sin(1.37 * t + 1), z + 0.6 * math.sin(0.47 * t + 2)])

    def update(self, dt, v, t):
        here = v.course()
        if self.base is None:
            self.base, self.sped, self.last = here.copy(), v.speed * np.array([math.sin(v.yaw), 0.0, math.cos(v.yaw)]), here
        # She follows the ship's way over the ground, not her tossing.
        self.sped += ((here - self.last) / max(dt, 1e-4) - self.sped) * (1 - math.exp(-dt / 3.0))
        self.last = here
        went = self.base.copy()
        self.base += self.sped * dt
        self.base += (here - self.base) * (1 - math.exp(-dt / 2.5))
        self.base_step = self.base - went
        a = math.pi / 2 - v.heading
        port, ahead = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
        p = self.place(t)
        beat = max(0.0, math.sin(2 * math.pi * t / 10.7 + 0.6) - 0.72) / 0.28      # 0 .. 1: two seconds in eleven
        beat = beat * beat * (3 - 2 * beat)
        self.rise += (0.5 * beat - self.rise) * (1 - math.exp(-dt / 0.9))
        at = self.base + port * p[0] + ahead * p[2] + np.array([0, p[1] + self.rise, 0])
        step = np.zeros(3) if self.was is None or dt <= 0 else (at - self.was) / dt - self.sped
        self.was = at.copy()
        turn = (step - self.way) / max(dt, 1e-4) if np.any(self.way) else np.zeros(3)
        self.way = step
        # Her head is to the wind and a good way round to where the ship is going: she crabs along beside her.
        w = -v.wind / np.linalg.norm(v.wind)
        f = 0.55 * w + 0.80 * ahead + 0.05 * step
        f[1] = 0.04 * step[1] + 0.05 * math.sin(0.61 * t + 0.4)
        f /= np.linalg.norm(f)
        side = np.cross([0, 1.0, 0], f)
        side /= np.linalg.norm(side)
        lean = 0.16 * math.sin(0.83 * t + 0.5) + 0.07 * math.sin(1.37 * t) + 0.12 * float(np.clip(turn @ side, -2, 2))
        self.bank += (lean - self.bank) * (1 - math.exp(-dt / 0.5))
        up = np.cross(f, side)
        x, y = side * math.cos(self.bank) - up * math.sin(self.bank), up * math.cos(self.bank) + side * math.sin(self.bank)
        from ship import quaternion
        self.at = at
        self.node.position.set(*map(float, at))
        self.node.quaternion.set(*quaternion(np.stack([x, y, f], 1)))
        self.glide.set_effective_weight(1.0 - beat)
        self.flap.set_effective_weight(max(beat, 1e-4))
        self.mixer.update(dt)
