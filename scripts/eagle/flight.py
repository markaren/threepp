"""The flying eagle: spread wings with slotted primaries, fanned tail, tucked feet, and its rig.

Bind pose: wings level and open. x is span (+ the bird's left), z forward. Every feather rides
rigidly on a bone chosen by where its quill sits; the outer primaries bend toward their tips.
"""
from __future__ import annotations

import math

import numpy as np

import body as B
import eagle
import feathers as F
import parts as P
from geo import Builder, lin, norm, smoothstep

JOINTS = ["root", "head", "tail", "l_shoulder", "l_elbow", "l_wrist", "l_fingers",
          "r_shoulder", "r_elbow", "r_wrist", "r_fingers", "l_thigh", "l_foot", "r_thigh", "r_foot"]
PARENT = [-1, 0, 0, 0, 3, 4, 5, 0, 7, 8, 9, 0, 0, 0, 0]
_LEFT = [(0.075, 0.035, 0.095), (0.290, 0.035, 0.045), (0.505, 0.030, 0.120), (0.665, 0.026, 0.080)]
BIND = np.array([(0.0, 0.0, 0.02), (0.0, 0.008, 0.240), (0.0, 0.015, -0.215)] + _LEFT
                + [(-x, y, z) for x, y, z in _LEFT]
                + [(0.037, -0.030, -0.070), (0.036, -0.044, -0.112), (-0.037, -0.030, -0.070), (-0.036, -0.044, -0.112)])
NJ = len(JOINTS)

# ------------------------------------------------------------------ the wing's shape
_X = [0.00, 0.06, 0.13, 0.22, 0.30, 0.40, 0.50, 0.57, 0.65, 0.72]
_LE = [0.160, 0.175, 0.170, 0.148, 0.134, 0.142, 0.160, 0.146, 0.118, 0.092]


def lead(x):
    return np.interp(np.abs(x), _X, _LE)


def camber(x, z):
    """Height of the wing's mean surface."""
    ax = np.abs(x)
    base = np.interp(ax, [0.0, 0.08, 0.3, 0.55, 0.75], [0.038, 0.042, 0.040, 0.031, 0.025])
    t = np.clip((lead(ax) - z) / 0.38, 0, 1.15)
    taper = 1 - 0.5 * smoothstep(0.5, 0.75, ax)
    return base + 0.030 * np.sin(np.pi * np.clip(t * 0.9, 0, 1)) * taper - 0.016 * t ** 2


def chord(x):
    return np.interp(np.abs(x), [0.02, 0.30, 0.50, 0.65, 0.73], [0.200, 0.140, 0.110, 0.070, 0.030])


def depth(x, z):
    """Half thickness of the arm above the mean surface."""
    th = np.interp(np.abs(x), [0.02, 0.12, 0.30, 0.50, 0.73], [0.056, 0.046, 0.030, 0.022, 0.008])
    s = np.clip((lead(x) - z) / chord(x), 0, 1)
    return th * 1.3 * np.sqrt(s) * (1 - s)


def top(x, z):
    return camber(x, z) + depth(x, z)


def under(x, z):
    return camber(x, z) - 0.6 * depth(x, z)


def _blade(b, side, base, tip, width, kind, colour, surface, offset, *, sag=0.0, rise=0.0, droop=0.0,
           roll=-0.07, camb=0.22, rng=None, k=11, face=1.0, tag=None):
    """One feather from `base` to `tip` in (x, z), hugging `surface` at height `offset`."""
    if hasattr(b, "tags"):
        b.tags.append(tag)
    u = np.linspace(0, 1, k)
    base, tip = np.asarray(base, float), np.asarray(tip, float)
    d = tip - base
    perp = np.array((-d[1], d[0])) / max(np.linalg.norm(d), 1e-6)
    xz = base + d * u[:, None] + perp * (sag * np.linalg.norm(d) * np.sin(np.pi * u))[:, None]
    x, z = xz[:, 0], xz[:, 1] - droop * u ** 2
    y = surface(x, z) + offset + rise * u ** 2
    pts = np.stack([x * side, y, z], 1)
    e = 0.004
    gx = (surface(x + e, z) - surface(x - e, z)) / (2 * e)
    gz = (surface(x, z + e) - surface(x, z - e)) / (2 * e)
    n = norm(np.stack([-gx * side * 0.6, np.ones(k), -gz * 0.6], 1)) * face
    grow = 0.72 + 0.28 * smoothstep(0.0, 0.3, u)
    F.card(b, pts, n, width * 0.5 * grow * (rng.uniform(0.92, 1.08) if rng else 1.0), kind,
           np.clip(colour, 0, 1), camber=camb, roll=roll * side * face + (rng.normal(0, 0.035) if rng else 0.0))


def _along(points, a):
    """Piecewise line through `points`, a in [0, 1]."""
    points = np.asarray(points, float)
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(a * d[-1], d, points[:, i]) for i in range(points.shape[1])])


def _row(b, side, rng, base, tip, n, width, kind, colour, surface, offset, *, spread=0.18, pale=0.0,
         jitter=0.25, group=None, **kw):
    for i in range(n):
        a = np.clip((i + rng.uniform(-jitter, jitter)) / max(n - 1, 1), 0, 1)
        B_ = _along(base, a) + rng.normal(0, 0.0022, 2)
        T = _along(tip, a) + rng.normal(0, 0.0040, 2)
        tone = 1 + rng.uniform(-spread, spread) + (rng.uniform(0.35, 0.9) if rng.random() < pale else 0.0)
        _blade(b, side, B_, T, width, kind, lin(*colour) * tone, surface, offset + rng.uniform(-0.0006, 0.0006),
               rng=rng, tag=(group, float(a), i), **kw)


# primaries, inner to outer: angle back-to-outward (deg), length, width, upturn, how much the tip flexes
PRIMARIES = [(9, 0.250, 0.060, 0.000, 0.0), (15, 0.268, 0.060, 0.000, 0.0), (23, 0.300, 0.058, 0.004, 0.0),
             (32, 0.355, 0.056, 0.012, 0.2), (42, 0.425, 0.053, 0.026, 0.5), (53, 0.475, 0.050, 0.042, 0.8),
             (63, 0.495, 0.048, 0.058, 1.0), (73, 0.472, 0.046, 0.068, 1.0), (82, 0.412, 0.043, 0.070, 1.0),
             (91, 0.310, 0.038, 0.062, 1.0)]


def wing(side, seed):
    """-> arm (skin), feathers, primaries [(builder, flex)] for the side +1 left, -1 right."""
    rng = np.random.default_rng(seed)
    arm = Builder()
    xs = np.linspace(0.025, 0.725, 90)
    al = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    X, A = np.meshgrid(xs, al, indexing="ij")
    s = (1 - np.cos(A)) / 2
    Z = lead(X) - 0.004 - s * chord(X)
    Y = np.where(np.sin(A) >= 0, top(X, Z) - 0.002, under(X, Z) + 0.001)
    Pm = np.stack([X * side, Y, Z], -1)
    axis = np.stack([X * side, camber(X, lead(X) - chord(X) * 0.5), lead(X) - chord(X) * 0.5], -1)
    arm.grid(Pm, np.stack([A / (2 * np.pi), (X - 0.025) * 2], -1), lin(66, 50, 37), outward=Pm - axis, wrap=False)

    b = Builder()
    b.tags = []
    # secondaries and tertials: the broad rear of the wing
    for off, shift, count in ((0.0000, 0.000, 15), (0.0022, 0.007, 14)):
        _row(b, side, rng, [(0.500 - shift, 0.088), (0.400, 0.048), (0.292 - shift, 0.024)],
             [(0.548 - shift, -0.178), (0.432, -0.230), (0.312 - shift, -0.250)],
             count, 0.052, "secondary", (53, 42, 35), camber, off, spread=0.14, group="sec")
    _row(b, side, rng, [(0.288, 0.026), (0.200, 0.028), (0.112, 0.068)],
         [(0.286, -0.250), (0.172, -0.236), (0.072, -0.170)],
         9, 0.060, "secondary", (82, 63, 47), camber, 0.0052, spread=0.2, group="tert")
    # coverts over the arm, finer toward the leading edge
    for off, shift in ((0.0030, 0.0), (0.0048, 0.008)):
        _row(b, side, rng, [(0.508 - shift, 0.112), (0.400, 0.086), (0.290, 0.062), (0.105 - shift, 0.100)],
             [(0.528 - shift, -0.025), (0.418, -0.062), (0.300, -0.082), (0.105 - shift, -0.040)],
             22, 0.032, "covert", (108, 83, 61), top, off, pale=0.14, spread=0.32, jitter=0.5, group="greater")
    for off, shift in ((0.0075, 0.0), (0.0092, 0.007)):
        _row(b, side, rng, [(0.505 - shift, 0.138), (0.400, 0.112), (0.290, 0.100), (0.098 - shift, 0.132)],
             [(0.515 - shift, 0.040), (0.408, 0.012), (0.294, 0.002), (0.096 - shift, 0.032)],
             24, 0.028, "covert", (128, 101, 75), top, off, pale=0.18, spread=0.40, jitter=0.6, group="median")
    xr = np.linspace(0.085, 0.515, 12)
    for k, off in enumerate((0.0115, 0.0132, 0.0148)):
        base = [(x, lead(x) - 0.010 - (2 - k) * 0.021) for x in xr]
        _row(b, side, rng, base, [(x + 0.006, z - 0.060 + k * 0.006) for x, z in base],
             30, 0.021, "covert", (124, 98, 74), top, off, pale=0.16, spread=0.42, jitter=0.7, group="lesser")
    base = [(x, lead(x) - 0.004) for x in np.linspace(0.055, 0.715, 20)]
    _row(b, side, rng, base, [(x + 0.008, z - 0.034) for x, z in base],
         78, 0.013, "contour", (104, 82, 62), top, 0.0135, spread=0.22, group="leading")
    # the hand: primary coverts, small coverts and the alula
    for i in range(13):
        a = i / 12
        x = 0.500 + 0.195 * a
        ang = math.radians(10 + 78 * a + rng.uniform(-3, 3))
        base = np.array((x, lead(x) - 0.040))
        L = 0.150 - 0.045 * a
        _blade(b, side, base, base + L * np.array((math.sin(ang), -math.cos(ang))), 0.030, "secondary",
               lin(58, 46, 38) * rng.uniform(0.8, 1.2), top, 0.0045 - 0.0001 * i, rng=rng, tag=("hand", a, i))
    for i in range(26):
        a = i / 25
        x = 0.505 + 0.200 * a
        ang = math.radians(14 + 74 * a + rng.uniform(-6, 6))
        base = np.array((x, lead(x) - 0.012 - rng.uniform(0, 0.012)))
        _blade(b, side, base, base + 0.062 * np.array((math.sin(ang), -math.cos(ang))), 0.022, "covert",
               lin(100, 78, 58) * rng.uniform(0.75, 1.35), top, 0.0095, rng=rng, tag=("hand", a, i))
    for L, deg, off in ((0.105, 76, 0.0145), (0.082, 68, 0.0160), (0.062, 58, 0.0172)):
        ang = math.radians(deg)
        base = np.array((0.498, lead(0.498) - 0.006))
        _blade(b, side, base, base + L * np.array((math.sin(ang), -math.cos(ang))), 0.022, "secondary",
               lin(58, 45, 36), top, off, rng=rng, tag=("hand", 1.0, 0))
    # underneath
    for dz, L, n, off, w, col in ((0.070, 0.115, 22, -0.0030, 0.036, (92, 70, 52)),
                                  (0.045, 0.082, 26, -0.0052, 0.030, (118, 90, 64)),
                                  (0.012, 0.058, 34, -0.0072, 0.022, (136, 106, 76))):
        base = [(x, lead(x) - dz) for x in np.linspace(0.080, 0.665, 14)]
        _row(b, side, rng, base, [(x + 0.012 + 0.05 * smoothstep(0.45, 0.66, x), z - L) for x, z in base],
             n, w, "covert", col, under, off, spread=0.28, face=-1.0, group="under")
    # scapulars bridging back and wing, running into the mantle
    for off, x0, x1, n, col in ((0.0150, 0.075, 0.150, 26, (106, 83, 62)), (0.0185, 0.052, 0.112, 24, (96, 75, 57)),
                                (0.0215, 0.032, 0.078, 20, (92, 72, 55))):
        _row(b, side, rng, [(x0 - 0.020, 0.185), (x0 + 0.010, 0.095), (x0, -0.020)],
             [(x1 - 0.030, 0.105), (x1 + 0.006, 0.000), (x1 - 0.045, -0.125)],
             n, 0.026, "covert", col, top, off, pale=0.10, spread=0.28, jitter=0.6, group="scap")

    primaries = []
    for i, (deg, L, w, rise, flex) in enumerate(PRIMARIES):
        one = Builder()
        one.tags = []
        a = i / 9
        base = np.array((0.502 + 0.188 * a, 0.100 - 0.012 * a))
        ang = math.radians(deg)
        tip = base + L * np.array((math.sin(ang), -math.cos(ang)))
        _blade(one, side, base, tip, w * 1.32, "primary", lin(41, 34, 32) * rng.uniform(0.85, 1.2), camber,
               -0.0010 - 0.0007 * i, rise=rise, droop=0.016 * flex, sag=-0.02, roll=-0.10, camb=0.26, k=18, tag=("prim", a, i))
        primaries.append((one, flex))
    return arm, b, primaries


# ------------------------------------------------------------------ tail, thighs, tucked feet
def tail(seed=21):
    """-> the fan (rides the tail bone), the coverts (stay on the body)."""
    rng = np.random.default_rng(seed)
    fan, cover = Builder(), Builder()
    u = np.linspace(0, 1, 14)
    for i in range(12):
        t = (i - 5.5) / 5.5
        side = np.sign(t)
        yaw = math.radians(t * 34.0 + rng.uniform(-1.2, 1.2))
        pitch = math.radians(-3.0)
        L = 0.305 - 0.095 * abs(t) ** 1.15 + rng.uniform(-0.005, 0.005)
        d = np.array((math.sin(yaw) * math.cos(pitch), math.sin(pitch), -math.cos(yaw) * math.cos(pitch)))
        up = norm((0.0, math.cos(pitch), math.sin(pitch)))
        base = np.array((t * 0.030, 0.022 - 0.004 * abs(t), -0.215))
        spine = base + d * (u * L)[:, None] - up * (0.008 * u ** 2)[:, None] - up * 0.0016 * abs(i - 5.5)
        F.card(fan, spine, np.tile(up, (len(u), 1)), 0.0300, "tail", lin(240, 235, 221) * rng.uniform(0.86, 1.04),
               camber=0.14, roll=-0.09 * side)
    for i in range(46):
        t = rng.uniform(-1, 1)
        base = np.array((t * 0.050, 0.045 - 0.018 * t * t + rng.uniform(-0.004, 0.006), -0.150 - rng.uniform(0, 0.07)))
        d = norm((t * 0.30, -0.10, -1.0))
        L = rng.uniform(0.070, 0.115)
        F.card(cover, base + d * (u * L)[:, None], np.tile(norm((t * 0.8, 1.0, -0.1)), (len(u), 1)), 0.015,
               "contour", lin(92, 72, 54) * rng.uniform(0.75, 1.35), camber=0.22, roll=rng.normal(0, 0.08))
    for i in range(70):
        t = rng.uniform(-1, 1)
        base = np.array((t * 0.056, -0.030 + 0.022 * t * t + rng.uniform(-0.006, 0.008), -0.110 - rng.uniform(0, 0.10)))
        d = norm((t * 0.22, 0.02 + rng.uniform(-0.1, 0.12), -1.0))
        L = rng.uniform(0.065, 0.105)
        F.card(cover, base + d * (u * L)[:, None], np.tile(norm((t * 0.9, -1.0, 0.0)), (len(u), 1)), 0.015,
               "contour2" if rng.random() < 0.5 else "fluff", lin(58, 42, 31) * rng.uniform(0.75, 1.3),
               camber=0.25, roll=rng.normal(0, 0.12))
    return fan, cover


def legs(seed=33):
    """The feathered thighs trailing back and the feet folded under the tail."""
    rng = np.random.default_rng(seed)
    feathers = Builder()
    u = np.linspace(0, 1, 7)
    along = norm((0.0, -0.25, -0.97))
    for sx in (1, -1):
        hip = np.array((sx * 0.037, -0.044, -0.085))
        for step, radius, length, n in ((0.000, 0.032, 0.095, 24), (0.035, 0.027, 0.080, 22), (0.068, 0.019, 0.055, 18)):
            for i in range(n):
                a = 2 * np.pi * (i + rng.uniform(-0.3, 0.3)) / n
                radial = norm(np.array((math.cos(a), math.sin(a) * 0.97, -math.sin(a) * 0.25)))
                base = hip + along * step + radial * radius
                d = norm(along + radial * 0.05 + rng.normal(0, 0.06, 3))
                L = length * rng.uniform(0.8, 1.2)
                F.card(feathers, base + d * (u * L)[:, None] - radial * (0.006 * u ** 2)[:, None],
                       np.tile(radial, (len(u), 1)), 0.010, "contour" if rng.random() < 0.65 else "fluff",
                       lin(72, 52, 37) * rng.uniform(0.7, 1.3), camber=0.3, roll=rng.normal(0, 0.12))
    stance = ((0.044, 0.030, 0.0, 0.0), (-0.044, 0.030, 0.0, 0.0))
    skin, claws = P.feet(stance, tuck=True)
    turn = math.radians(76)
    c, s = math.cos(turn), math.sin(turn)
    R = np.array(((1, 0, 0), (0, c, -s), (0, s, c)))

    def move(b):
        for k in range(len(b.P)):
            sx = 1.0 if b.P[k][:, 0].mean() > 0 else -1.0
            pivot = np.array((sx * (0.044 - 0.007), 0.135, -0.026))
            hip = np.array((sx * 0.036, -0.044, -0.112))
            b.P[k] = hip + (b.P[k] - pivot) @ R.T
            b.N[k] = b.N[k] @ R.T
        return b

    return feathers, move(skin), move(claws)


# ------------------------------------------------------------------ weights
def _hot(n, joint):
    W = np.zeros((n, NJ))
    W[:, joint] = 1
    return W


def span_weights(x, side):
    ax = np.abs(np.atleast_1d(x))
    b1 = smoothstep(0.050, 0.125, ax)
    b2 = smoothstep(0.255, 0.325, ax)
    b3 = smoothstep(0.478, 0.530, ax)
    W = np.zeros((len(ax), NJ))
    first = 3 if side > 0 else 7
    W[:, 0] = 1 - b1
    W[:, first] = b1 * (1 - b2)
    W[:, first + 1] = b1 * b2 * (1 - b3)
    W[:, first + 2] = b1 * b2 * b3
    return W


def head_weights(z):
    h = smoothstep(0.205, 0.305, np.atleast_1d(z))
    W = np.zeros((len(h), NJ))
    W[:, 0], W[:, 1] = 1 - h, h
    return W


class Piece:
    """One mesh of the rig: bind arrays, weights and what it is made of."""

    def __init__(self, name, material):
        self.name, self.material = name, material
        self.b, self.W = Builder(), []

    def add(self, builder, weights):
        """weights(P, UV) -> (n, NJ), asked once for every grid in the builder."""
        for k in range(len(builder.P)):
            self.b.add(builder.P[k], builder.N[k], builder.UV[k], builder.C[k], builder.I[k] - builder.I[k].min())
            self.W.append(weights(builder.P[k], builder.UV[k]))

    def finish(self):
        self.P, self.N, self.UV, self.C, self.I = self.b.arrays()
        self.W = np.concatenate(self.W)
        self.active = [(j, np.nonzero(self.W[:, j] > 1e-5)[0]) for j in range(NJ)]
        self.active = [(j, i) for j, i in self.active if len(i)]


def _rigid_span(side):
    # a feather moves as one: weighted by where its quill sits (the card's first row)
    return lambda p, uv: np.repeat(span_weights(p[:5, 0].mean(), side), len(p), 0)


def _flex(side, flex):
    def weights(p, uv):
        W = np.repeat(span_weights(p[:5, 0].mean(), side), len(p), 0)
        bend = smoothstep(0.30, 0.85, uv[:, 1]) * flex
        wrist = 5 if side > 0 else 9
        W[:, wrist + 1] = W[:, wrist] * bend
        W[:, wrist] *= 1 - bend
        return W
    return weights


def build(verbose=True):
    loft = B.Loft(B.FLIGHT)
    colour = B.Colour(loft)
    atlas, atlas_normal = F.atlas()
    up_map, up_rough = P.beak_textures(True)
    low_map, low_rough = P.beak_textures(False)
    scales, scales_normal = P.toe_maps()
    mats = eagle.materials(dict(atlas=atlas, atlas_normal=atlas_normal, up=up_map, up_rough=up_rough, low=low_map,
                                low_rough=low_rough, iris=P.iris_texture(), scales=scales,
                                scales_normal=scales_normal))
    pieces = {name: Piece(name, spec) for name, spec in mats.items()}
    root = lambda p, uv: _hot(len(p), 0)

    # body, neck and head
    def hidden(p):  # the wing roots lie over the flanks
        return (np.abs(p[:, 0]) > 0.070) & (p[:, 1] > -0.005) & (p[:, 2] > -0.11) & (p[:, 2] < 0.17)

    contour = B.plumage(loft, colour, hidden=hidden)
    contour.extend(B.bristles(loft))
    core = B.core(loft, colour)
    eagle.greyer(contour, 0.24)
    eagle.greyer(core, 0.20)
    pieces["plumage"].add(contour, lambda p, uv: np.repeat(head_weights(p[:4, 2].mean()), len(p), 0))
    pieces["skin"].add(core, lambda p, uv: head_weights(p[:, 2]))
    up, low = P.beak(loft)
    for name, builder in (("beak_upper", up), ("beak_lower", low), ("eyes", P.eyes(loft)), ("lids", P.lids(loft))):
        pieces[name].add(builder, lambda p, uv: _hot(len(p), 1))

    for side, seed in ((1, 5), (-1, 6)):
        arm, feathers, primaries = wing(side, seed)
        eagle.greyer(feathers, 0.24)
        pieces["skin"].add(arm, lambda p, uv, side=side: span_weights(p[:, 0], side))
        pieces["plumage"].add(feathers, _rigid_span(side))
        for one, flex in primaries:
            eagle.greyer(one, 0.24)
            pieces["plumage"].add(one, _flex(side, flex))

    fan, cover = tail()
    pieces["plumage"].add(fan, lambda p, uv: _hot(len(p), 2))
    pieces["plumage"].add(cover, root)
    thighs, skin, claws = legs()
    pieces["plumage"].add(thighs, root)
    pieces["feet"].add(skin, root)
    pieces["talons"].add(claws, root)

    out = list(pieces.values())
    for piece in out:
        piece.finish()
    if verbose:
        print(f"  flight: {sum(len(p.I) for p in out)} triangles", flush=True)
    return out


# ------------------------------------------------------------------ motion
PERIOD = 0.62  # one wingbeat, s

GLIDE = dict(shoulder=(0.0, 4.0, 5.0), elbow=(0.0, -1.0, 1.0), wrist=(0.0, 2.0, 4.0), fingers=(0.0, 0.0, 9.0),
             lift=0.0, pitch=0.0, tail=0.0)


def stroke_angle(phase):
    """0 at the top of the stroke, pi at the bottom, reached after 0.56 of it; it never changes speed abruptly."""
    p = 2 * math.pi * (phase % 1.0)
    return p - 0.195 * (1 - math.cos(p))


def half(s):
    """The positive half of a swing, 0..1, rounded where it begins: a wing turns over, it does not bounce."""
    soft = lambda v: 0.5 * (v + math.sqrt(v * v + 0.06))
    return (soft(s) - soft(-1.0)) / (soft(1.0) - soft(-1.0))


def beat(phase):
    """Joint angles (twist, sweep back, raise) in degrees at a point of the wingbeat; 0 = wings up."""
    a = stroke_angle(phase)
    down, rise = half(math.sin(a)), half(-math.sin(a))
    return dict(
        shoulder=(8 * down - 7 * rise, 3 + 11 * rise, 6 + 33 * math.cos(a)),
        elbow=(2 * down, -9 * rise, 5 * math.cos(a - 0.5)),
        wrist=(5 * down - 6 * rise, 27 * rise, 2 + 11 * down - 24 * rise),
        fingers=(0.0, 8 * rise, 3 + 10 * down - 10 * rise),
        lift=-0.024 * math.cos(a - 0.6),
        pitch=1.8 * math.sin(a),
        tail=-3.0 * math.sin(a - 0.6),
    )


def mix(a, b, w):
    out = {}
    for k in a:
        out[k] = tuple((1 - w) * x + w * y for x, y in zip(a[k], b[k])) if isinstance(a[k], tuple) else (1 - w) * a[k] + w * b[k]
    return out


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = {0: (1, 2), 1: (2, 0), 2: (0, 1)}[axis]
    R = np.eye(3)
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = -s, s
    return R


def local_pose(pose):
    """-> per joint rotation matrices and translations relative to the bind pose."""
    R = [np.eye(3) for _ in range(NJ)]
    T = np.zeros((NJ, 3))
    T[0] = (0, pose["lift"], 0)
    R[0] = rot(0, pose["pitch"])
    R[1] = rot(0, -pose["pitch"])  # the head holds still while the body works
    T[1] = (0, -0.8 * pose["lift"], 0)
    R[2] = rot(0, pose["tail"])
    for k, name in enumerate(("shoulder", "elbow", "wrist", "fingers")):
        twist, sweep, raise_ = pose[name]
        for side, first in ((1, 3), (-1, 7)):
            R[first + k] = rot(1, side * sweep) @ rot(2, side * raise_) @ rot(0, twist)
    return R, T


def world_pose(pose):
    R, T = local_pose(pose)
    Rw, Tw = [None] * NJ, np.zeros((NJ, 3))
    for j, p in enumerate(PARENT):
        if p < 0:
            Rw[j], Tw[j] = R[j], BIND[j] + T[j]
        else:
            Rw[j] = Rw[p] @ R[j]
            Tw[j] = Tw[p] + Rw[p] @ (BIND[j] - BIND[p] + T[j])
    return Rw, Tw


def skin(piece, pose):
    """-> posed positions and normals of a piece."""
    Rw, Tw = world_pose(pose)
    P_, N_ = np.zeros_like(piece.P), np.zeros_like(piece.N)
    for j, idx in piece.active:
        w = piece.W[idx, j][:, None]
        P_[idx] += w * ((piece.P[idx] - BIND[j]) @ Rw[j].T + Tw[j])
        N_[idx] += w * (piece.N[idx] @ Rw[j].T)
    return P_, norm(N_)


def sequence(t, length):
    """Three or so wingbeats, a glide, and beating again; loops over `length`."""
    g = smoothstep(1.55, 2.05, t) * smoothstep(length - 0.62, length - 1.10, t)
    return mix(beat(t / PERIOD), GLIDE, float(g))
