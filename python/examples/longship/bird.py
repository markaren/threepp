"""The sea eagle that keeps her company: the white-tailed eagle of scripts/eagle, riding the gale beside the ship.

She hangs head to the wind and sweeps across it and back, a lying figure of eight: up into the wind as she turns at
either end, down and away across the middle. Where that takes her, what the gusts do and how the air heaves over the
waves settle the rest: her head is where the air comes from, she leans as far as the turn asks, her wings give under the
load and draw in when she runs, and she beats them when the climbing has cost more than the air gave back. The model is
built once (twenty seconds) into assets/built.
"""
import math
import os
import subprocess
import sys

import numpy as np

import threepp as tp

from ship import quaternion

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


G = 9.81
PERIOD = 0.62                                 # s: one wingbeat of the "Flap" clip, wings up at 0
WINGS = [("shoulder", 0), ("elbow", 1), ("wrist", 2), ("fingers", 3)]


def smooth(a, b, x):
    u = min(max((x - a) / (b - a), 0.0), 1.0)
    return u * u * (3 - 2 * u)


def turned(twist, sweep, lift):
    """A joint's turn from how it is twisted, swept back and raised (rad), as (x, y, z, w): about y, then z, then x."""
    (sx, cx), (sy, cy), (sz, cz) = ((math.sin(0.5 * a), math.cos(0.5 * a)) for a in (twist, sweep, lift))
    return times(times((0, sy, 0, cy), (0, 0, sz, cz)), (sx, 0, 0, cx))


def times(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


class Eagle:
    def __init__(self, scene):
        got = tp.GLTFLoader().load(FILE)
        self.node = got.scene
        self.bones = {}

        def ready(o):
            if isinstance(o, tp.Mesh):
                o.frustum_culled = False              # (its bounds do not follow the wings)
                o.cast_shadow = o.receive_shadow = True
            elif isinstance(o, tp.Bone):
                self.bones[o.name] = [o, None]
        self.node.traverse(ready)
        self.mixer = tp.AnimationMixer(self.node)
        clips = {c.name: c for c in got.animations}
        self.glide, self.flap = (self.mixer.clip_action(clips[n]) for n in ("Glide", "Flap"))
        self.glide.play()
        self.flap.play()
        self.flap.time_scale = 0.0                    # (she says where in the beat she is)
        self.chance = np.random.default_rng(11)
        self.gust, self.gusting = np.zeros(3), np.zeros(3)
        self.off, self.off_way = np.zeros(3), np.zeros(3)      # what the air has done to the way she meant to go
        self.base, self.at, self.way = None, np.zeros(3), np.zeros(3)
        self.air = self.load = self.roll = self.spent = 0.0
        self.tuck, self.speed, self.bank = 0.3, None, None
        self.stroke, self.beats = 0.0, 0.0             # where in a run of wingbeats she is, and how many it has
        self.beating, self.rested = 0.0, 0.0
        scene.add(self.node)

    def lane(self, t):
        """Where she means to be of the ship's middle: to port, up, ahead (m)."""
        x = 13.0 * math.cos(2 * math.pi * (t - 10) / 97)                   # slowly round the ship,
        z = 8.0 + 6.0 * math.sin(2 * math.pi * (t - 10) / 61)
        up = 10.0 + 9.0 * math.exp(-(x / 11.5) ** 2)                       # and well over the rigging
        p = 2 * math.pi * t / 14.0 + 0.7 * math.sin(0.113 * t)
        size = 1 + 0.22 * math.sin(0.171 * t + 1)
        over, into = 8.5 * size * math.sin(p), -3.4 * size * math.sin(2 * p + 0.25)
        return np.array([x + into * self.into[0] + over * self.into[1], up - 2.5 * size * math.sin(2 * p - 0.15), z + into * self.into[1] - over * self.into[0]])

    def update(self, dt, v, t):
        dt = max(dt, 1e-4)
        here = v.course()
        if self.base is None:
            self.base, self.sped, self.last = here.copy(), v.speed * np.array([math.sin(v.yaw), 0.0, math.cos(v.yaw)]), here
        # She keeps the ship's course over the ground,
        self.sped += ((here - self.last) / dt - self.sped) * (1 - math.exp(-dt / 3.0))
        self.last = here
        self.base += self.sped * dt
        self.base += (here - self.base) * (1 - math.exp(-dt / 2.5))
        a = math.pi / 2 - v.heading
        axes = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1.0, 0], [math.sin(a), 0, math.cos(a)]])     # port, up, ahead
        self.into = -(axes @ v.wind)[[0, 2]] / np.linalg.norm(v.wind)
        h = 0.05
        p0, p1, p2 = (self.lane(t + k) for k in (-h, 0.0, h))
        way, turn = (p2 - p0) / (2 * h) @ axes, (p0 - 2 * p1 + p2) / (h * h) @ axes
        # and the air takes her off it: gusts, and its heaving over the waves, which she rides.
        k = math.exp(-dt / 0.55)
        self.gusting = self.gusting * k + math.sqrt(1 - k * k) * self.chance.standard_normal(3) * (0.9, 1.7, 0.9)
        self.gust += (self.gusting - self.gust) * (1 - math.exp(-dt / 0.35))
        sea = float(v.ocean.sample_height(float(self.at[0]), float(self.at[2]))) if self.at.any() else 0.0
        was, self.air = self.air, self.air + (0.45 * sea - self.air) * (1 - math.exp(-dt / 0.5))
        lifted = (self.air - was) / dt
        push = self.gust + 1.7 * (np.array([0, self.air, 0]) - self.off) - 2.0 * self.off_way
        push[1] += 1.3 * self.beating
        self.off_way += push * dt
        self.off += self.off_way * dt
        self.at = self.base + p1 @ axes + self.off
        self.way = self.sped + way + self.off_way
        # The air comes at her from ahead. What holds her up and turns her is square to it, and her back is to that.
        wind = v.wind * (max(self.at[1], 2.0) / 10) ** 0.11
        f = self.way - wind
        speed = float(np.linalg.norm(f))
        f /= speed
        lift = turn + push + (0, G, 0)
        lift -= f * (lift @ f)
        load = float(np.linalg.norm(lift)) / G
        lift /= load * G
        f += math.radians(3.0) * load * lift
        f /= np.linalg.norm(f)
        lift -= f * (lift @ f)
        lift /= np.linalg.norm(lift)
        side = np.cross(lift, f)
        bank = math.atan2(side[1], lift[1])
        rate = 0.0 if self.bank is None else (bank - self.bank) / dt
        self.bank = bank
        self.node.position.set(*map(float, self.at))
        self.node.quaternion.set(*quaternion(np.stack([side, lift, f], 1)))
        # What it costs her: height and speed won, and a metre a second of sinking, less what the air rose with her.
        faster = 0.0 if self.speed is None else (speed - self.speed) / dt
        self.speed = speed
        self.spent = max(self.spent + (G * (self.way[1] + 0.6 - 0.5 * lifted) + 0.5 * speed * faster) * dt, -12.0)
        self._beat(dt)
        self.load += (load - 1 - self.load) * (1 - math.exp(-dt / 0.10))
        self.roll += (rate - self.roll) * (1 - math.exp(-dt / 0.15))
        draw = min(max(0.34 - 0.13 * self.way[1] + 0.05 * (speed - 24), 0.0), 1.0) * (1 - self.beating)
        self.tuck += (draw - self.tuck) * (1 - math.exp(-dt / 0.45))
        self._pose(dt, math.atan2(f[0], f[2]) - a)

    def _beat(self, dt):
        """A few wingbeats when she has spent enough, begun and ended where a beat passes through the gliding wing."""
        self.rested += dt
        if self.beats == 0 and self.spent > 45 and self.rested > 4.0:
            self.stroke, self.beats = 0.76, 3.25 + float(self.chance.integers(0, 2))
        if self.beats:
            left = self.beats - self.stroke
            self.beating = smooth(0.76, 1.15, self.stroke) * (0.25 + 0.75 * smooth(0.2, 1.5, left)) * smooth(0.0, 0.45, left)
            self.stroke += dt / PERIOD * (0.86 + 0.22 * smooth(0.3, 2.0, left))
            self.spent = max(self.spent - 45 * self.beating * dt / PERIOD, -12.0)
            if left <= 0:
                self.beats = self.beating = self.rested = 0.0
        self.flap.time = (self.stroke % 1.0) * PERIOD

    def _pose(self, dt, off_course):
        for bone, q in self.bones.values():           # (back to what the clips made of them: they write only what they change)
            if q:
                bone.quaternion.set(*q)
        self.glide.set_effective_weight(1.0 - self.beating)
        self.flap.set_effective_weight(max(self.beating, 1e-4))
        self.mixer.update(dt)
        for held in self.bones.values():
            q = held[0].quaternion
            held[1] = (q.x, q.y, q.z, q.w)
        n, k = min(max(self.load, -0.6), 0.9), self.tuck
        roll = min(max(self.roll, -1.2), 1.2)

        def put(name, *turn):
            bone, q = self.bones[name]
            bone.quaternion.set(*times(q, turned(*map(math.radians, turn))))
        for s, l in ((1, "l_"), (-1, "r_")):
            # The wing gives under the load, most at its tips; drawn in, it is an M; and a twist of it rolls her.
            give = -7.0 * s * roll
            put(l + "shoulder", give, s * 9 * k, s * (9 * n + 3 * k))
            put(l + "elbow", 0.4 * give, -s * 15 * k, s * 3 * n)
            put(l + "wrist", give, s * 25 * k, s * (6 * n - 7 * k))
            put(l + "fingers", 0.0, s * 5 * k, s * 15 * n)
        lean = math.degrees(self.bank)
        put("tail", -5 * n + 3 * k, 0.0, -0.45 * lean)
        # Her head stays level whatever the rest of her does, and turns a little to where the ship is going.
        look = (-math.degrees(off_course) + 180) % 360 - 180
        put("head", 0.0, 0.30 * min(max(look, -80), 80), -min(max(0.8 * lean, -24), 24))
