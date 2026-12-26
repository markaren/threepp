"""Bronze: a robot welds a ship's propeller, bead by bead, on a bright morning.

    py -3.12 film.py                          the film, 1920 x 1080
    py -3.12 film.py --still 3.0 out.png      one frame
    py -3.12 film.py --sheet out.png          twelve frames on one sheet
    py -3.12 film.py --gl ...                 the same in OpenGL, quick, for blocking
    py -3.12 film.py --shot B --scale 0.5     one shot, half size
    py -3.12 film.py --develop                the look changed: from the kept negatives, no rendering

The renderer hands over light, and darkroom.py makes the picture of it. Every frame is a function of its time alone.
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

import threepp as tp  # noqa: E402
from threepp import capture  # noqa: E402
from threepp.lesson.media import ffmpeg_exe  # noqa: E402

import darkroom  # noqa: E402
import propeller as pr  # noqa: E402
import robot as rb  # noqa: E402
import stage as st  # noqa: E402

FPS = 30
SHOTS = {"A": (0.0, 6.5), "B": (6.5, 16.0), "C": (16.0, 23.5)}
LENGTH = 23.5
OUT = HERE.parent / "out" / "propeller_film"
MARGIN = 4  # pixels rendered beyond the picture on every side: the outermost ones are faulty after upscaling
FFMPEG = os.environ.get("FFMPEG") or ffmpeg_exe(prefer="path")

A_LAYER = 61            # the layer being laid in the close shot
A_U = (0.150, 0.252)    # where along the section it goes from and to: 16 mm a second


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def keys(t, table):
    """Smooth through (time, value...) rows."""
    T = np.array([r[0] for r in table], float)
    V = np.array([np.concatenate([np.atleast_1d(v) for v in r[1:]]) for r in table], float)
    if t <= T[0]:
        return V[0]
    if t >= T[-1]:
        return V[-1]
    i = int(np.searchsorted(T, t, side="right") - 1)
    d = np.empty_like(V)
    d[1:-1] = (V[2:] - V[:-2]) / (T[2:] - T[:-2])[:, None]
    d[0] = d[-1] = 0
    h = T[i + 1] - T[i]
    x = (t - T[i]) / h
    return ((2 * x ** 3 - 3 * x ** 2 + 1) * V[i] + (x ** 3 - 2 * x ** 2 + x) * h * d[i]
            + (-2 * x ** 3 + 3 * x ** 2) * V[i + 1] + (x ** 3 - x ** 2) * h * d[i + 1])


# --------------------------------------------------------------------------- #
# What happens when
# --------------------------------------------------------------------------- #

class TimeLapse:
    """Shot B: four blades, the table turning on between them. Times count from the shot's start."""

    GROW = (1.87, 1.95, 1.90, 1.85)
    TURN = 0.62

    def __init__(self):
        self.start, t = [], 0.0  # the arc burns across the cut
        for g in self.GROW:
            self.start.append(t)
            t += g + self.TURN
        self.end = t - self.TURN

    def blade(self, t):
        """(which blade is worked on, the layer it has reached, is the arc lit)"""
        for k in range(4):
            a, b = self.start[k], self.start[k] + self.GROW[k]
            if t < b + (self.TURN * 0.5 if k < 3 else 99):
                x = np.clip((t - a) / (b - a), 0, 1)
                x = x + 0.05 * np.sin(2 * math.pi * x) / (2 * math.pi)
                h0 = A_LAYER if k == 0 else 0.0
                return k, h0 + (pr.LAYERS - h0) * x, a <= t <= b
        raise AssertionError

    def burnt(self, t):
        """Seconds the arc has been lit."""
        return sum(min(max(t - a, 0.0), g) for a, g in zip(self.start, self.GROW))

    def turn(self, t):
        """The table's angle, in quarter turns done."""
        q = 0.0
        for k in range(3):
            b = self.start[k] + self.GROW[k]
            q += float(ease((t - b - 0.04) / (self.TURN - 0.08)))
        return q


LAPSE = TimeLapse()
SWEEP = 0.95  # seconds for the torch to go over the blade and back, in the time-lapse


LAPSE_AIM = np.array([0.536, -0.767, 0.352])  # kept through the time-lapse: turning the torch makes the wrist race


def torch_target(t):
    """The wire's end, the tool's rotation, both in the robot's frame, before smoothing."""
    if t < SHOTS["A"][1]:
        u = bead_u(t)
        tip, R, at = st.weld_target(A_LAYER + 1, u, tilt=40.0, lean=0.16)
        return tip, R
    if t < SHOTS["C"][0]:
        x = t - SHOTS["B"][0]
        k, h, lit = LAPSE.blade(x)
        v = 0.25 + 0.185 * math.sin(2 * math.pi * x / SWEEP)
        a, b = (st.weld_target(min(h, pr.LAYERS), w)[2] for w in (v, 1 - v))
        R = rb.pose(LAPSE_AIM, [0, 1, 0])
        tip = 0.5 * (a + b) - LAPSE_AIM * 0.010
        if k < 3 and x > LAPSE.start[k] + LAPSE.GROW[k] + 0.12 or k > 0 and x < LAPSE.start[k] - 0.12:
            # Out of the way of the blades while the table turns.
            tip = np.array([1.35, 1.42, 0.0])
        return tip, R
    x = t - SHOTS["C"][0]
    a, b = (st.weld_target(pr.LAYERS, w)[2] for w in (0.25, 0.75))
    tip = 0.5 * (a + b) - LAPSE_AIM * 0.010
    home = np.array([1.05, 1.72, -0.40])
    w = float(ease((x - 0.7) / 4.4))
    lift = np.array([-0.22, 0.20, 0.0]) * math.sin(math.pi * w)
    aim0 = LAPSE_AIM
    aim1 = np.array([0.62, -0.55, 0.50])
    aim = aim0 * (1 - w) + aim1 * w
    return tip * (1 - w) + home * w + lift, rb.pose(aim, [0, 1, 0])


def bead_u(t):
    x = (t - SHOTS["A"][0]) / (SHOTS["A"][1] - SHOTS["A"][0])
    return A_U[0] + (A_U[1] - A_U[0]) * x


class ArmPath:
    """Joint angles over the whole film, sampled finely and smoothed: motors do not jump."""

    RATE = 240

    def __init__(self):
        n = int(LENGTH * self.RATE) + 2
        self.q = np.zeros((n, 6))
        T = np.arange(n) / self.RATE
        tips, aims = np.zeros((n, 3)), np.zeros((n, 3))
        for i, t in enumerate(T):
            tip, R = torch_target(min(t, LENGTH - 1e-6))
            tips[i], aims[i] = tip, R @ rb.AIM
        near = None
        for name, (a, b) in SHOTS.items():
            s = (T >= a - 1e-9) & (T < b) if b < LENGTH else (T >= a - 1e-9)
            if name == "B":
                tips[s] = gaussian_filter1d(tips[s], 0.075 * self.RATE, axis=0, mode="nearest")
                aims[s] = gaussian_filter1d(aims[s], 0.10 * self.RATE, axis=0, mode="nearest")
            elif name == "C":
                tips[s] = gaussian_filter1d(tips[s], 0.05 * self.RATE, axis=0, mode="nearest")
        for i in range(n):
            q = rb.solve(tips[i], rb.pose(aims[i], [0, 1, 0]), near)
            if q is None:
                raise RuntimeError(f"out of reach at {T[i]:.2f} s: {tips[i]}")
            self.q[i] = near = q
        self.tips = tips
        step = np.abs(np.diff(self.q, axis=0)).max(1) * self.RATE
        cuts = [int(SHOTS[k][0] * self.RATE) for k in ("B", "C")]
        for c in cuts:
            step[max(c - 2, 0):c + 2] = 0
        print(f"arm: fastest joint {np.degrees(step.max()):.0f} deg/s at {T[step.argmax()]:.2f} s", flush=True)

    def at(self, t):
        x = np.clip(t * self.RATE, 0, len(self.q) - 1)
        shot = next(k for k, (a, b) in SHOTS.items() if t < b or b == LENGTH)
        i = int(x)
        j = min(i + 1, len(self.q) - 1)
        if j / self.RATE >= SHOTS[shot][1] and shot != "C":
            j = i
        f = x - i
        return self.q[i] * (1 - f) + self.q[j] * f


class Sparks:
    """Spatter: beads of metal thrown from the pool, each on its own path. Drawn as rows of small
    glows after the upscaler, which breaks streaks this thin into dots; so what the lens does to them is done here."""

    LIFE = (0.10, 0.62)
    HEAT = 5            # one field to each step of its cooling
    SOFT = 4            # and to each halving of its light by the lens
    MOST = 400          # glows along the way a spark goes in one exposure
    HALF = 0.28         # of its radius: where a glow has faded to half

    def __init__(self, scene):
        self.fields = []
        for b in range(self.HEAT * self.SOFT):
            c = tp.ParticleField.Config()
            c.capacity = 8192
            c.w_semantic = tp.ParticleField.WSemantic.Radius
            f = tp.ParticleField.create(c)
            hot = ((b // self.SOFT + 0.5) / self.HEAT) ** 0.8
            rgb = (np.array([1.0, 0.26, 0.02]) * (1 - hot) + np.array([1.0, 0.58, 0.18]) * hot) * (0.07 + hot ** 2) * 4.2 * 0.5 ** (b % self.SOFT)
            f.set_billboard_repr(tp.Color(*rgb), tp.Color(*rgb), 1.0, 0.35)
            B = f.billboard_repr
            B.enabled = True
            B.size_taper = B.fade_power = B.bright_jitter = 0.0
            B.core_weight = 0.0
            B.near_fade = 0.05
            B.glow = 0.30
            f.frustum_culled = False
            scene.add(f)
            self.fields.append(f)
        rng = np.random.default_rng(12)
        # Bursts: the arc spits, then runs quiet.
        T = np.arange(0, LENGTH, 1 / 600)
        rate = np.zeros_like(T)
        for i, t in enumerate(T):
            if t < SHOTS["A"][1]:
                rate[i] = 190 * (0.25 + 1.9 * max(0.0, math.sin(t * 2.9) * math.sin(t * 7.1 + 1.0)) ** 1.5)
            elif t < SHOTS["C"][0]:
                rate[i] = 330 * (LAPSE.blade(t - SHOTS["B"][0])[2])
        born = np.flatnonzero(rng.random(len(T)) < rate / 600)
        self.born = T[born]
        k = len(born)
        self.life = rng.uniform(*self.LIFE, k)
        self.speed = rng.gamma(3.0, 0.42, k) + 0.35
        self.dir = rng.normal(size=(k, 3))
        self.dir[:, 1] = np.abs(self.dir[:, 1]) * 0.8 + 0.2
        self.dir[:, 0] -= 0.9  # out from the blade, towards the robot
        self.dir /= np.linalg.norm(self.dir, axis=1)[:, None]
        self.size = 0.0007 + 0.0011 * rng.random(k) ** 2
        self.shot = np.searchsorted([SHOTS["B"][0], SHOTS["C"][0]], self.born, side="right")

    def place(self, t, dt, source, lens):
        """`source(t)` is where the pool was at the time; `lens` is (eye, where it looks, tangent of half the
        height it sees, distance in focus, radius of its opening)."""
        now = np.searchsorted([SHOTS["B"][0], SHOTS["C"][0]], t, side="right")
        s = np.flatnonzero((self.born <= t) & (self.born + self.life > t) & (self.shot == now))
        P, F = np.zeros((0, 4), np.float32), np.zeros(0, int)
        if len(s):
            left = 1 - (t - self.born[s]) / self.life[s]
            drag, g = 1.6, np.array([0, -9.81, 0])
            P0 = np.stack([source(x) for x in self.born[s]])
            v0 = self.dir[s] * self.speed[s][:, None]

            def at(age):
                age = np.maximum(age, 0)[:, None]
                e = np.exp(-drag * age)
                return P0 + (v0 - g / drag) * (1 - e) / drag + g / drag * age
            a, b = at(t - self.born[s]), at(t - dt - self.born[s])
            eye, ahead, tall, focus, opening = lens
            depth = np.maximum((a - eye) @ ahead, 0.05)
            r = self.size[s] * (0.35 + 0.65 * left)
            # Out of focus, and never thinner than the picture can hold, whose glows are drawn at half its size: wider, and
            # as much fainter.
            wide = np.sqrt(r ** 2 + (opening * np.abs(depth - focus) / focus) ** 2 + (1.05 * depth * tall / 540) ** 2)
            soft = np.clip(np.rint(np.log2(wide / r)), 0, self.SOFT - 1).astype(int)
            n = np.clip(np.ceil(np.linalg.norm(a - b, axis=1) / (0.8 * wide)), 1, self.MOST).astype(int)
            i = np.repeat(np.arange(len(s)), n)
            w = (np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[i]
            P = np.concatenate([a[i] + (b[i] - a[i]) * w[:, None], wide[i, None] / self.HALF], 1).astype(np.float32)
            F = (np.clip((left * self.HEAT).astype(int), 0, self.HEAT - 1) * self.SOFT + soft)[i]
        for b, f in enumerate(self.fields):
            q = P[F == b][:f.capacity]
            f.submit(np.ascontiguousarray(q) if len(q) else np.array([[0, -50, 0, 0.0001]], np.float32), 0.0)


class Fume:
    """The thin smoke that rises from the pool: puffs so close that they make a thread, which parts in strands, curls
    and thins out. Soft sprites the sun lights, one field to each age."""

    BINS = 12
    LIFE = 3.0
    RATE = 240.0
    RISE = 0.24
    STRANDS = 3

    def __init__(self, scene):
        tex = tp.TextureLoader().load(str(st.DATA / "textures" / "smokeparticle.png"))
        self.fields = []
        for b in range(self.BINS):
            c = tp.ParticleField.Config()
            c.capacity = 160
            c.w_semantic = tp.ParticleField.WSemantic.Radius
            f = tp.ParticleField.create(c)
            B = f.billboard_repr
            f.set_billboard_repr(tp.Color(0.78, 0.84, 0.92), tp.Color(0.78, 0.84, 0.92), 1.0, 1.0)
            B.enabled = True
            B.alpha_over = True
            B.texture = tex
            B.lit = True
            B.lit_ambient = 0.30
            B.lit_phase_g = 0.60
            B.softness = 1.0
            B.core_weight = 0.0
            B.size_taper = 0.0
            B.fade_power = 0.0
            B.soft_distance = 0.10
            B.near_fade = 0.12
            f.frustum_culled = False
            scene.add(f)
            self.fields.append(f)
        # A puff spreads what smoke it has over its disc.
        x = (np.arange(self.BINS) + 0.5) / self.BINS
        self.thick = (0.006 / self._radius(x)) ** 1.3 * (1 - x) ** 0.8
        rng = np.random.default_rng(77)
        self.r = rng.random((4096, 4))
        # Eddies, large to small: how fast they pass the pool, how far they carry the thread.
        self.eddy = [(w, a, *rng.uniform(0, 6.28, 2)) for w, a in ((1.2, 0.065), (2.9, 0.050), (6.5, 0.026), (13.0, 0.010))]

    @staticmethod
    def _radius(x):
        return 0.0045 + 0.042 * x ** 0.9

    def place(self, t, source, lit, big, eye, thick):
        for f, a in zip(self.fields, self.thick):
            f.billboard_repr.opacity = float(thick * a)
        first = math.ceil((t - self.LIFE) * self.RATE)
        P, A = [], []
        for i in range(first, int(t * self.RATE) + 1):
            b = i / self.RATE  # before the film began, too: the arc was burning
            if not lit(max(b, 0.0), t):
                continue
            r = self.r[i % 4096]
            age = t - b
            x = age / self.LIFE
            if not 0 <= x < 1:
                continue
            dx = dz = 0.0
            for w, a, p0, p1 in self.eddy:
                grown = a * (1 - math.exp(-age * w * 0.35)) * (0.35 + age)
                dx += grown * math.sin(w * b * 1.9 - 0.8 * age + p0 + 1.3 * (i % self.STRANDS))
                dz += grown * math.sin(w * b * 1.7 - 0.6 * age + p1 + 1.9 * (i % self.STRANDS))
            rad = self._radius(x) * (0.8 + 0.4 * r[3]) * big
            p = source(max(b, 0.0)) + [0.05 * age + dx + 0.3 * rad * (r[0] - .5), 0.010 + self.RISE * age * (1 - 0.22 * x), 0.03 * age + dz + 0.3 * rad * (r[1] - .5)]
            P.append(np.append(p, rad))
            A.append(x)
        P, A = np.array(P, np.float32).reshape(-1, 4), np.array(A)
        for b, f in enumerate(self.fields):
            q = P[(A * self.BINS).astype(int) == b] if len(P) else P
            if len(q):
                q = q[np.argsort(-np.linalg.norm(q[:, :3] - eye, axis=1))]
                f.submit(q, 0.0)
            else:
                f.submit(np.array([[0, -50, 0, -1.0]], np.float32), 0.0)


# --------------------------------------------------------------------------- #
# The film
# --------------------------------------------------------------------------- #

class Film:

    def __init__(self, size, gl=False, scale=0.67):
        self.gl, self.size = gl, size
        r = self.r = capture.make_renderer("gl" if gl else "vulkan", size if gl else tuple(x + 2 * MARGIN for x in size), title="Bronze")
        r.shadow_map_enabled = True
        if gl:
            r.tone_mapping, r.tone_mapping_exposure = tp.ToneMapping.ACESFilmic, 0.95
        else:
            darkroom.expose(r)
            self.darkroom = darkroom.Darkroom(size)
            r.render_scale = scale
            r.sun_angular_radius = 0.27
            r.depth_of_field = True
            r.motion_blur = 1.0  # over one step: joins the pictures a frame is the mean of
        self.build()

    def build(self):
        """Everything but the renderer."""
        t0, gl, size, r = time.time(), self.gl, self.size, self.r
        self.stage = st.Stage(gl)
        S = self.stage
        self.arm = ArmPath()
        self.sparks = None if gl else Sparks(S.scene)
        self.fume = None if gl else Fume(S.scene)
        if not gl:
            for m in (S.blade.skin, S.blade.top, S.flame):
                r.set_emissive_casts_light(m, False)
        self.camera = tp.PerspectiveCamera(30, size[0] / size[1], 0.02, 300)
        self.shot, self.pools = None, {}
        print(f"stage set in {time.time() - t0:.0f} s", flush=True)

    # The pool, in the world.
    def pool(self, t):
        if t < SHOTS["A"][1]:
            u = bead_u(t)
            return st.weld_target(A_LAYER + 0.8, u)[2] + st.ROBOT
        if t not in self.pools:  # each spark and puff asks for its own birth again and again
            R, o = rb.frames(self.arm.at(min(t, SHOTS["C"][0] - 1e-4)))[6]
            self.pools[t] = R @ (rb.TIP + rb.AIM * 0.010) + o + st.ROBOT
        return self.pools[t]

    def lit(self, t):
        if t < SHOTS["A"][1]:
            return True
        if t < SHOTS["C"][0]:
            return bool(LAPSE.blade(t - SHOTS["B"][0])[2])
        return False

    def set(self, t, dt):
        S, r = self.stage, self.r
        shot = next(k for k, (a, b) in SHOTS.items() if t < b or k == "C")
        cut = shot != self.shot
        self.shot = shot
        x = t - SHOTS[shot][0]
        q = self.arm.at(t)
        S.robot.set_joints(q, spool=t * 0.35 if shot == "A" else 5.0 * LAPSE.burnt(t - SHOTS["B"][0]))

        # The blades.
        beads = S.blade.beads
        quarter = 0.0
        if shot == "A":
            S.put_growing(0)
            S.hub.welded(1)
            self._show([], None)
            u = bead_u(t)
            front = A_LAYER + 1 / (1 + np.exp((beads.u - u) / 0.0030))
            front = np.maximum(front, A_LAYER + 1 / (1 + np.exp((0.9 - beads.u) / 0.0050)))  # where this bead began

            def trail(v):
                back = np.where(v < u, u - v, 9)
                return np.where(v < u, 0.74 * np.exp(-back / 0.0085) + 0.26 * np.exp(-back / 0.030), 1.0 * np.exp(-(v - u) / 0.004))
            S.blade.grow(front, u, trail)
        elif shot == "B":
            k, h, on = LAPSE.blade(x)
            quarter = LAPSE.turn(x)
            S.put_growing(k)
            S.hub.welded(k + 1)
            self._show(range(k), None)
            v = 0.25 + 0.185 * math.sin(2 * math.pi * x / SWEEP)
            done = LAPSE.start[k] + LAPSE.GROW[k]
            cool = 1.0 if on else (math.exp(-(x - done) / 0.16) if x > done else 0.0)

            def trail(w):
                m = np.minimum(w, 1 - w)
                return cool * (0.34 + 0.55 * np.exp(-np.abs(m - v) / 0.04))
            S.blade.grow(np.full(len(beads.u), max(h, 0.05)), v, trail)
        else:
            # The blades have changed places: the polished one looks at the camera.
            quarter = 3.0
            S.put_growing(None)
            S.hub.welded(4, ground=True)
            self._show(range(4), POLISHED)
        S.table.turn.rotation.y = math.pi - quarter * math.pi / 2

        # The sun climbs through the time-lapse.
        w = float(ease((t - SHOTS["B"][0] - 0.2) / (SHOTS["B"][1] - SHOTS["B"][0] - 0.4)))
        S.set_sun(27.0 + 8.0 * w, 26.0 - 39.0 * w)
        S.clock.set({"A": 7.70, "B": 7.78 + 2.6 * w, "C": 10.62}[shot])

        # The arc: a flicker that never quite goes out.
        on = self.lit(t)
        p = self.pool(t)
        flick = 0.80 + 0.13 * math.sin(t * 191.0) + 0.09 * math.sin(t * 83.0 + 1.0) + 0.10 * math.sin(t * 317.0 + 2.0)
        R, o = rb.frames(q)[6]
        wire, aim = R @ rb.TIP + o + st.ROBOT, R @ rb.AIM
        S.flame.visible = on
        S.flame.position.set(*map(float, wire))
        S.flame.quaternion.set_from_axis_angle(tp.Vector3(0.0, *(float(v) / math.hypot(aim[1], aim[2]) for v in (-aim[2], aim[1]))), math.acos(aim[0]))
        k = (0.0055 if shot == "A" else 0.0110) * (0.85 + 0.3 * flick)
        S.flame.scale.set(max(float((p - wire) @ aim), 0.004), k, k)
        S.arc.position.set(*map(float, p - aim * (0.020 if shot == "A" else 0.035)))
        S.arc.intensity = float(on) * flick * (0.90 if shot == "A" else 3.2)

        eye, to, fov, focus, stop = self.look(shot, x, p)
        c = self.camera
        c.fov = float(fov)
        c.update_projection_matrix()
        c.position.set(*map(float, eye))
        c.look_at(tp.Vector3(*map(float, to)))
        if self.fume:
            ahead, tall = np.subtract(to, eye), math.tan(math.radians(fov) / 2)
            self.sparks.place(t, dt, self.pool, (np.asarray(eye), ahead / np.linalg.norm(ahead), tall, float(focus), 0.012 / tall / stop / 2))
            start = SHOTS[shot][0]
            self.fume.place(t, self.pool, lambda b, now: (self.lit(b) and (b >= start or shot != "B")), 1.0 if shot == "A" else 1.6, np.asarray(eye), 0.0034 if shot == "A" else 0.0006)
            r.focus_distance = float(focus)
            r.set_camera_exposure(float(stop), 1 / 60, 100)
            r.sim_time = t
            if cut:
                r.camera_cut()
        return cut

    def _show(self, ribbed, polished):
        S = self.stage
        for k in range(4):
            S.raw[k].visible = k in ribbed and k != polished
            S.polished[k].visible = k == polished and k in ribbed

    def look(self, shot, x, pool):
        sway = np.array([math.sin(x * 0.9) + 0.5 * math.sin(x * 2.3 + 1), math.sin(x * 1.1 + 2) + 0.5 * math.sin(x * 1.9), 0])
        P = st.PROP
        if shot == "A":
            v = keys(x, [(0, (0.10, 1.40, -3.38), (0.775, 1.065, -4.08), 25.0), (6.5, (0.20, 1.29, -3.47), (0.690, 1.055, -4.03), 17.5)])
            eye, to = v[:3] + 0.0012 * sway, v[3:6]
            return eye, to, v[6], (pool - eye) @ (to - eye) / np.linalg.norm(to - eye), 8.0
        if shot == "B":
            v = keys(x, [(0, (2.95, 1.62, 0.55), (0.18, 1.10, -4.1), 37.0), (9.5, (1.75, 1.80, 0.15), (0.40, 1.06, -4.1), 34.0)])
            eye, to = v[:3] + 0.003 * sway, v[3:6]
            return eye, to, v[6], np.linalg.norm(P - eye), 2.2
        v = keys(x, [(0, (1.95, 1.62, -2.75), (0.35, 1.24, -4.10), 32.0), (3.4, (2.30, 1.48, -2.10), (0.98, 1.07, -3.85), 33.0),
                     (7.5, (1.90, 1.29, -2.12), (1.17, 1.00, -3.62), 28.0)])
        eye, to = v[:3] + 0.002 * sway, v[3:6]
        near = np.array([1.20, 1.06, -3.40])
        return eye, to, v[6], np.linalg.norm(near - eye), keys(x, [(0, 5.6), (7.5, 2.8)])[0]

    def frame(self, t, steps=4, shutter=0.55, settle=0):
        """The light at t as an (H, W, 3) float32 array: the mean of the steps the shutter is open for.
        In OpenGL, the picture in 8 bits."""
        dt = 1 / FPS / steps
        for i in range(settle):
            b = max(t - max(settle - i, 1) * dt, 0.0) if i > settle - 12 else max(t - 11 * dt, 0.0)
            if i == 0 or i > settle - 12:
                self.set(b if self._same_shot(b, t) else t, dt)
            self.r.render(self.stage.scene, self.camera)
        total, n = None, 0
        for i in range(steps):
            u = t + i * dt
            if u >= LENGTH or not self._same_shot(u, t):
                break
            cut = self.set(u, dt)
            if cut and not settle and not self.gl:
                # Let light and history settle on the first picture of a shot.
                for _ in range(120):
                    self.r.render(self.stage.scene, self.camera)
            self.r.render(self.stage.scene, self.camera)
            if i < max(1, round(steps * shutter)):
                img = np.asarray(self.r.read_pixels())[..., :3]
                img = img.astype(np.float32) ** 2.2 if self.gl else darkroom.light(img[MARGIN:-MARGIN, MARGIN:-MARGIN])
                total = img if total is None else total + img
                n += 1
        return np.clip(np.rint((total / n) ** (1 / 2.2)), 0, 255).astype(np.uint8) if self.gl else total / np.float32(n)

    def picture(self, t, *a, **k):
        x = self.frame(t, *a, **k)
        return x if self.gl else self.darkroom.develop(x, round(t * FPS))

    @staticmethod
    def _same_shot(a, b):
        f = lambda t: sum(t >= v[0] for v in SHOTS.values())
        return f(a) == f(b)


POLISHED = 0  # which blade is polished in the last shot: the one that points at the lane


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--still", nargs="+")
    ap.add_argument("--sheet")
    ap.add_argument("--times", type=float, nargs="*")
    ap.add_argument("--shot")
    ap.add_argument("--gl", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--render-scale", type=float, default=0.77)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--settle", type=int, default=90)
    ap.add_argument("--develop", action="store_true")
    ap.add_argument("--out", default=str(OUT / "bronze_silent.mp4"), help="each shot goes to its own file beside it, then they are joined")
    a = ap.parse_args()
    size = (int(1920 * a.scale) // 2 * 2, int(1080 * a.scale) // 2 * 2)
    film = None if a.develop else Film(size, a.gl, a.render_scale)
    settle = 0 if a.gl else a.settle
    if a.still:
        img = film.picture(float(a.still[0]), a.steps, settle=settle)
        capture.write_png(a.still[1], img)
        if not a.gl:
            print(capture.Frame(img, "vulkan", 1, size, dict(film.r.frame_timings), list(film.r.pass_timings)).report())
        return
    if a.sheet:
        T = a.times or [0.1, 2.2, 4.3, 6.4, 6.8, 9.3, 11.6, 15.6, 16.1, 18.2, 20.6, 23.3]
        k = 2 if len(T) <= 4 else 3
        tiles = []
        for t in T:
            tiles.append(film.picture(t, a.steps, settle=settle))
        while len(tiles) % k:
            tiles.append(np.zeros_like(tiles[0]))
        capture.write_png(a.sheet, np.concatenate([np.concatenate(tiles[i:i + k], 1) for i in range(0, len(tiles), k)]))
        return
    if not FFMPEG:
        raise SystemExit("no ffmpeg on PATH; set FFMPEG to one, or pip install imageio-ffmpeg")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = {k: out.with_name(f"{out.stem}_{k}.mp4") for k in SHOTS}
    for k in a.shot or SHOTS:
        encode(film, k, a.steps, size, parts[k])
    if all(p.exists() for p in parts.values()):
        join(parts.values(), out)


def encode(film, shot, steps, size, path):
    """One shot into its own file, which takes its name only when it is whole. Its negatives are kept beside it;
    without a film they are what the shot is made from."""
    n0, n1 = (round(x * FPS) for x in SHOTS[shot])
    half, kept = path.with_suffix(".part.mp4"), path.parent / f"negatives_{size[1]}"
    if film is None and not all((kept / f"{i:04d}.png").exists() for i in range(n0, n1)):
        raise SystemExit(f"shot {shot} is not whole in {kept}: render it, or give an --out in the folder it was rendered to")
    kept.mkdir(exist_ok=True)
    enc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                            "-c:v", "libx264", "-preset", "slow", "-tune", "grain", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(half)], stdin=subprocess.PIPE)
    room = film.darkroom if film and not film.gl else darkroom.Darkroom(size)

    def develop(i, x):
        if x is None:
            x = darkroom.fetch(kept / f"{i:04d}.png")
        elif x.dtype != np.uint8:
            darkroom.keep(kept / f"{i:04d}.png", x)
        return x if x.dtype == np.uint8 else room.develop(x, i)
    began, line = time.time(), collections.deque()
    with ThreadPoolExecutor(3 if film else 8) as pool:
        for i in range(n0, n1):
            line.append(pool.submit(develop, i, film.frame(i / FPS, steps) if film else None))
            while line and (len(line) > 12 or i == n1 - 1 or line[0].done()):
                enc.stdin.write(line.popleft().result().tobytes())
            done = i - n0 + 1
            if done % 30 == 0:
                print(f"{shot} {done}/{n1 - n0} frames, {(time.time() - began) / done:.2f} s each", flush=True)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    half.replace(path)
    print("wrote", path, flush=True)


def join(parts, out):
    names = out.with_suffix(".txt")
    names.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(names), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    names.unlink()
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
