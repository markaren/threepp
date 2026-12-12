"""Head, neck and trunk as one loft along a spine, and the contour plumage laid on it.

World: metres, +z forward, +y up, +x the bird's left, y = 0 where the toes grip.
Head parts are written in head coordinates (x left, y up, z to the bill), origin between the eyes.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import feathers as F
from geo import Builder, fbm, lin, noise, norm, smoothstep

EYE_X = 0.0258  # eye centres in head coordinates: (+-EYE_X, 0, 0)

# z, y, rx, ry dorsal, ry ventral, x offset (head turn)
PERCH = [
    (0.2010, 0.4530, 0.0100, 0.0165, 0.0165, 0.0158),  # 0 the face funnels into the bill
    (0.1800, 0.4500, 0.0212, 0.0250, 0.0275, 0.0125),  # 1 the lores: bill and eye stand well apart
    (0.1555, 0.4515, 0.0316, 0.0325, 0.0352, 0.0088),  # 2 eye
    (0.1260, 0.4455, 0.0374, 0.0357, 0.0460, 0.0042),  # 3 back of skull
    (0.0975, 0.4210, 0.0425, 0.0408, 0.0540, 0.0012),  # 4 nape
    (0.0700, 0.3710, 0.0570, 0.0500, 0.0650, 0.0000),  # 5 neck base
    (0.0480, 0.2980, 0.0865, 0.0720, 0.0970, 0.0),     # 6 chest
    (-0.0020, 0.2180, 0.1000, 0.0820, 0.1020, 0.0),
    (-0.0540, 0.1580, 0.0930, 0.0770, 0.0860, 0.0),    # 8 belly
    (-0.1120, 0.1170, 0.0690, 0.0550, 0.0580, 0.0),
    (-0.1750, 0.0900, 0.0440, 0.0300, 0.0320, 0.0),    # 10 tail base
    (-0.2200, 0.0700, 0.0150, 0.0100, 0.0100, 0.0),
]


# the same bird stretched out level for flight (same stations as PERCH)
FLIGHT = [
    (0.4095, 0.0347, 0.0100, 0.0165, 0.0165, 0.0),
    (0.3885, 0.0313, 0.0212, 0.0250, 0.0275, 0.0),
    (0.3640, 0.0325, 0.0316, 0.0325, 0.0352, 0.0),
    (0.3345, 0.0290, 0.0366, 0.0350, 0.0430, 0.0),
    (0.3030, 0.0210, 0.0385, 0.0378, 0.0465, 0.0),
    (0.2480, 0.0090, 0.0500, 0.0480, 0.0600, 0.0),
    (0.1650, 0.0000, 0.0900, 0.0720, 0.0920, 0.0),
    (0.0650, -0.0040, 0.1020, 0.0800, 0.0960, 0.0),
    (-0.0350, -0.0010, 0.0930, 0.0740, 0.0820, 0.0),
    (-0.1300, 0.0070, 0.0700, 0.0540, 0.0580, 0.0),
    (-0.2150, 0.0140, 0.0450, 0.0310, 0.0320, 0.0),
    (-0.2650, 0.0160, 0.0150, 0.0100, 0.0100, 0.0),
]


def sgnpow(v, e):
    return np.sign(v) * np.abs(v) ** e


class Loft:
    def __init__(self, ctrl=PERCH, eye_key=2, head_pitch=0.0):
        c = np.array(ctrl, float)
        xyz = np.stack([c[:, 5], c[:, 1], c[:, 0]], 1)
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        self.keys = d
        self.S = d[-1]
        self.eye_s = d[eye_key]
        # dense tables, smoothed: a sharp bend would fold the rings over each other at the throat
        ds = 0.0006
        self.grid = np.arange(-0.07, self.S + 0.07, ds)
        inner = np.clip(self.grid, 0, self.S)
        spline = PchipInterpolator(d, xyz, axis=0)
        pos = spline(inner)
        head_dir, tail_dir = norm(spline(0.004) - spline(0.0)), norm(spline(self.S) - spline(self.S - 0.004))
        pos += np.minimum(self.grid, 0)[:, None] * head_dir + np.maximum(self.grid - self.S, 0)[:, None] * tail_dir
        self.pos = gaussian_filter1d(pos, 0.011 / ds, axis=0, mode="nearest")
        self.tan = norm(gaussian_filter1d(np.gradient(self.pos, axis=0), 0.019 / ds, axis=0, mode="nearest"))
        self.rad = gaussian_filter1d(PchipInterpolator(d, c[:, 2:5], axis=0)(inner), 0.007 / ds, axis=0,
                                     mode="nearest")
        # the head frame, taken at the eyes
        t, f, r, n = self.frame(np.array(self.eye_s))
        self.R = np.stack([r, n, f])  # rows: head x, y, z in world
        self.O = self.center(np.array(self.eye_s)) + n * 0.0006

    def _table(self, table, s):
        s = np.asarray(s, float)
        return np.stack([np.interp(s, self.grid, table[:, i]) for i in range(3)], -1)

    def center(self, s):
        return self._table(self.pos, s)

    def radius_f(self, s):
        return self._table(self.rad, s)

    def frame(self, s):
        t = norm(self._table(self.tan, s))
        f = -t
        r = norm(np.cross((0.0, 1.0, 0.0), f))
        n = np.cross(f, r)
        return t, f, r, n

    # ---- head coordinates
    def to_world(self, local):
        return self.O + np.asarray(local, float) @ self.R

    def to_head(self, p):
        return (np.asarray(p, float) - self.O) @ self.R.T

    # ---- surface
    def raw_point(self, s, th):
        s = np.asarray(s, float)
        th = np.asarray(th, float)
        _, _, r, n = self.frame(s)
        rad = self.radius_f(np.clip(s, 0, self.S))
        rx, rt, rb = rad[..., 0], rad[..., 1], rad[..., 2]
        sn, cs = np.sin(th), np.cos(th)
        ry = rb + (rt - rb) * smoothstep(-0.6, 0.6, sn)
        return (self.center(s) + r * (rx * sgnpow(cs, 0.92))[..., None]
                + n * (ry * sgnpow(sn, 0.92))[..., None])

    def features(self, p, s):
        """Eye sockets, brows, lores and cheeks, as sideways pushes in head coordinates."""
        q = self.to_head(p)
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        near = (np.asarray(s) < self.keys[4]) & (np.abs(x) > 0.008)
        side = np.sign(x) * smoothstep(0.008, 0.022, np.abs(x))
        d_eye = np.hypot(z - 0.0005, (y - 0.0) * 1.08)
        socket = -0.0050 * np.exp(-(d_eye / 0.0114) ** 4)
        # the shelf over the eye runs down toward the bill: it is what makes an eagle scowl
        over = y - (0.0115 - 0.15 * (z - 0.002))
        brow = 0.0092 * np.exp(-((((z - 0.005) / 0.0230) ** 2 + (over / 0.0046) ** 2) ** 2))
        lore = -0.0030 * np.exp(-(((z - 0.025) / 0.014) ** 2 + ((y + 0.001) / 0.0095) ** 2))
        cheek = 0.0016 * np.exp(-(((z + 0.008) / 0.016) ** 2 + ((y + 0.018) / 0.010) ** 2))
        push = np.where(near, (socket + brow + lore + cheek) * side, 0.0)
        # the brow also hangs a little over the eye
        drop = np.where(near, -0.0042 * np.exp(-(((z - 0.004) / 0.019) ** 2 + (over / 0.0044) ** 2))
                        * np.abs(side), 0.0)
        notch = np.where(near, -0.0050 * np.exp(-((y + 0.0175) / 0.0065) ** 2) * smoothstep(0.028, 0.040, z), 0.0)
        return p + push[..., None] * self.R[0] + drop[..., None] * self.R[1] + notch[..., None] * self.R[2]

    def point(self, s, th):
        return self.features(self.raw_point(s, th), s)

    def normal(self, s, th):
        ds, dt = 0.0016, 0.05
        a = self.point(s + ds, th) - self.point(s - ds, th)
        b = self.point(s, th + dt) - self.point(s, th - dt)
        return norm(np.cross(a, b))

    def perimeter(self, s):
        th = np.linspace(0, 2 * np.pi, 49)
        p = self.raw_point(np.full(49, s), th)
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


# ------------------------------------------------------------------ colour
# per control point: ventral and dorsal sRGB
VENTRAL = [(206, 194, 170), (206, 192, 166), (204, 188, 160), (198, 180, 150), (176, 154, 122), (148, 121, 92),
           (116, 90, 66), (88, 66, 48), (66, 48, 35), (56, 41, 31), (54, 40, 30), (54, 40, 30)]
DORSAL = [(168, 152, 126), (170, 152, 124), (170, 150, 122), (172, 150, 120), (166, 142, 112), (138, 114, 88),
          (108, 85, 64), (92, 72, 55), (82, 64, 50), (80, 62, 48), (82, 64, 49), (84, 66, 50)]


class Colour:
    def __init__(self, loft):
        self.v = PchipInterpolator(loft.keys, np.array([lin(*c) for c in VENTRAL]), axis=0)
        self.d = PchipInterpolator(loft.keys, np.array([lin(*c) for c in DORSAL]), axis=0)
        self.S = loft.S

    def __call__(self, s, th, p):
        s = np.clip(s, 0, self.S)
        w = smoothstep(-0.35, 0.75, np.sin(th))[..., None]
        c = self.v(s) * (1 - w) + self.d(s) * w
        mottle = 1 + 0.30 * fbm(p, 0.045, 3, 5) + 0.18 * noise(p, 0.011, 9)
        return np.clip(c * mottle[..., None], 0, 1)


# ------------------------------------------------------------------ the skin under the feathers
def core(loft, colour):
    ns, nt = 330, 180
    s = np.linspace(0, loft.S, ns)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    S, T = np.meshgrid(s, th, indexing="ij")
    P = loft.point(S, T)
    C = colour(S, T, P) * 0.62
    q = loft.to_head(P)
    y, z = q[..., 1], q[..., 2]
    head = S < loft.keys[3]
    # bare skin of the lores and round the eye
    bare = np.exp(-((((z - 0.026) / 0.020) ** 2 + ((y + 0.001) / 0.0125) ** 2) ** 2))
    bare = np.maximum(bare, np.exp(-(np.hypot(z, y) / 0.0128) ** 4)) * head
    skin = lin(150, 138, 108) * (1 + 0.22 * noise(P, 0.0016, 3))[..., None]
    skin = skin * (1 - 0.72 * smoothstep(0.004, 0.009, y))[..., None]          # in the shade of the brow
    C = C * (1 - bare[..., None]) + skin * bare[..., None]
    # close the two ends
    _, f0, _, _ = loft.frame(np.array(0.0))
    first = np.broadcast_to(loft.center(np.array(0.0)), (1, nt, 3))
    last = np.broadcast_to(loft.center(np.array(loft.S + 0.004)), (1, nt, 3))
    P = np.concatenate([first, P, last], 0)
    C = np.concatenate([C[:1], C, C[-1:]], 0)
    _, _, r, n = loft.frame(np.r_[0.0, s, loft.S])
    out = r[:, None, :] * np.cos(th)[None, :, None] + n[:, None, :] * np.sin(th)[None, :, None]
    b = Builder()
    uv = np.stack(np.meshgrid(np.linspace(0, 5, nt + 1), np.linspace(0, 12, ns + 2)), -1)
    b.grid(P, uv, C, outward=out, wrap=True)
    return b


# ------------------------------------------------------------------ contour plumage
#          spacing s, spacing round, length, width (mm), lift
LAYOUT = {0: (3.0, 3.2, 11, 3.2, 0.02), 2: (3.4, 3.6, 17, 4.4, 0.04), 3: (4.4, 5.0, 29, 6.5, 0.07),
          4: (7.0, 7.6, 52, 10.5, 0.11), 5: (9.0, 9.5, 60, 14, 0.11), 6: (11.5, 12, 58, 22, 0.085),
          8: (13, 13.5, 70, 27, 0.095), 10: (13, 13, 82, 25, 0.11), 11: (12, 12, 70, 22, 0.10)}


# the part of the flank (z, y) that the folded wing lies over
UNDER_WING = np.array([(0.075, 0.250), (0.050, 0.305), (-0.020, 0.305), (-0.110, 0.230), (-0.190, 0.150),
                       (-0.290, 0.050), (-0.190, 0.075), (-0.060, 0.115), (0.030, 0.165)])


def inside(poly, z, y):
    hit = np.zeros(z.shape, bool)
    for (z0, y0), (z1, y1) in zip(poly, np.roll(poly, -1, 0)):
        cross = (y0 > y) != (y1 > y)
        hit ^= cross & (z < z0 + (z1 - z0) * (y - y0) / (y1 - y0 + 1e-12))
    return hit


def gape_y(z):
    """Height of the mouth line in head coordinates: from under the eye forward to the bill."""
    return np.interp(z, (-0.0090, 0.0015, 0.012, 0.024, 0.034, 0.040, 0.046, 0.052),
                     (-0.0262, -0.0238, -0.0203, -0.0162, -0.0125, -0.0105, -0.0090, -0.0078))


def layout(loft, seed=11):
    """Where the contour feathers sit (loft coordinates) and what each is like."""
    rng = np.random.default_rng(seed)
    ks = sorted(LAYOUT)
    table = PchipInterpolator(loft.keys[ks], np.array([LAYOUT[k] for k in ks], float), axis=0)
    base = {k: [] for k in ("s", "th", "L", "W", "lift", "yaw", "kind", "tone", "roll", "sink")}
    s, row = 0.004, 0
    while s < loft.S - 0.003:
        sp_s, sp_t, L, W, lift = table(s)
        n = max(int(loft.perimeter(s) / (sp_t * 1e-3)), 10)
        th = (np.arange(n) + 0.5 * (row % 2) + rng.uniform(-0.22, 0.22, n)) * 2 * np.pi / n
        sj = s + rng.uniform(-0.3, 0.3, n) * sp_s * 1e-3
        for j in range(n):
            if s < loft.keys[3]:
                kind = "hackle"
            elif s < loft.keys[6] - 0.02:
                kind = "hackle" if rng.random() < 0.82 else "contour2"
            elif s > loft.keys[9]:
                kind = "fluff" if rng.random() < 0.5 else "contour"
            else:
                kind = "contour" if rng.random() < 0.62 else "contour2"
            shaggy = 1.0
            if loft.keys[4] - 0.025 < s < loft.keys[5] + 0.01 and np.sin(th[j]) > 0.2:
                shaggy = 1.7  # the loose hackles of the nape
            if loft.keys[5] < s and np.sin(th[j]) > 0.35 and rng.random() < 0.3:
                shaggy = 1.8
            # the throat and foreneck lie flat, easing in from the chin
            under = smoothstep(0.2, -0.5, np.sin(th[j])) * smoothstep(loft.keys[2], loft.keys[3], s)
            shaggy *= 1 - 0.68 * under * smoothstep(loft.keys[7], loft.keys[5], s)
            tone = 1.0 + rng.uniform(-0.2, 0.2)
            if loft.keys[5] < s < loft.keys[9] and rng.random() < 0.075:
                tone = rng.uniform(1.5, 2.2)  # bleached feathers that mottle the adult
            base["s"].append(sj[j])
            base["th"].append(th[j])
            base["L"].append(L * 1e-3 * rng.uniform(0.82, 1.2))
            base["W"].append(W * 1e-3 * rng.uniform(0.85, 1.15))
            base["lift"].append(lift * shaggy * rng.uniform(0.5, 1.6))
            base["yaw"].append(rng.normal(0, 0.10))
            base["kind"].append(kind)
            base["tone"].append(tone)
            base["roll"].append(rng.normal(0, 0.11))
            base["sink"].append(rng.uniform(0.0006, 0.0017))
        s += sp_s * 1e-3
        row += 1
    a = {k: np.array(v) for k, v in base.items()}

    q = loft.to_head(loft.point(a["s"], a["th"]))
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    head = a["s"] < loft.keys[3]
    eye = head & (np.hypot(z - 0.0015, (y + 0.0004) * 1.1) < 0.0122) & (np.abs(x) > 0.012)
    lore = head & (((z - 0.027) / 0.017) ** 2 + ((y + 0.001) / 0.0105) ** 2 < 1.0) & (np.abs(x) > 0.006)
    mouth = head & (z > 0.0) & (np.abs(y - gape_y(z)) < 0.0042) & (np.abs(x) > 0.004)
    a = {k: v[~(eye | lore | mouth)] for k, v in a.items()}
    # feathers that start close behind the eye must not reach across it
    q = loft.to_head(loft.point(a["s"], a["th"]))
    front = (a["s"] < loft.keys[3]) & (q[:, 2] > 0.004)
    a["L"] = np.where(front & (np.abs(q[:, 1]) < 0.02), np.minimum(a["L"], 0.010), a["L"])
    a["L"] = np.where(front & (np.abs(q[:, 1] - gape_y(q[:, 2]) - 0.004) < 0.007), np.minimum(a["L"], 0.0065), a["L"])
    return a


def under_folded_wing(loft, a):
    P0 = loft.point(a["s"], a["th"])
    return (a["s"] > loft.keys[6]) & (np.abs(P0[:, 0]) > 0.022) & inside(UNDER_WING, P0[:, 2], P0[:, 1])


def cards(loft, colour, a, tuck=None):
    """Lay the feathers of a layout on a loft; those in `tuck` shrink away under the skin."""
    if tuck is not None:
        a = dict(a, L=np.where(tuck, a["L"] * 0.3, a["L"]), lift=np.where(tuck, 0.0, a["lift"]),
                 sink=np.where(tuck, -0.006, a["sink"]))
    P0 = loft.point(a["s"], a["th"])
    K = 6
    u = np.linspace(0, 1, K)
    radius = loft.radius_f(np.clip(a["s"], 0, loft.S))
    radius = (radius[:, 0] + radius[:, 1] + radius[:, 2]) / 3
    Su = a["s"][:, None] + u[None, :] * (a["L"] * np.cos(a["yaw"]))[:, None]
    Tu = a["th"][:, None] + u[None, :] * (a["L"] * np.sin(a["yaw"]) / radius)[:, None]
    Q = loft.point(Su, Tu)
    N = loft.normal(Su, Tu)
    out = a["sink"][:, None] + a["lift"][:, None] * a["L"][:, None] * u[None, :] ** 1.5
    spine = Q + N * out[..., None]
    col = colour(a["s"] + a["L"] * 0.5, a["th"], P0) * a["tone"][:, None]
    col = col * np.where(a["kind"] == "hackle", 1.22, 1.08)[:, None]          # their tiles darken toward the root

    b = Builder()
    grow = smoothstep(0.0, 0.35, u) * 0.35 + 0.65
    for i in range(len(P0)):
        F.card(b, spine[i], N[i], a["W"][i] * 0.5 * grow, a["kind"][i], np.clip(col[i], 0, 1),
               camber=0.22, nv=4, roll=a["roll"][i])
    return b


def plumage(loft, colour, seed=11, hidden=None):
    a = layout(loft, seed)
    covered = under_folded_wing(loft, a) if hidden is None else hidden(loft.point(a["s"], a["th"]))
    return cards(loft, colour, {k: v[~covered] for k, v in a.items()})


def true_skin(loft):
    """(side, y, z) -> the skin's sideways position with brows, lores and cheeks, in head coordinates."""
    S, T = np.meshgrid(np.linspace(0.0, loft.eye_s + 0.03, 90), np.linspace(-1.5, 1.4, 90), indexing="ij")
    f = {}
    for sx in (1, -1):
        q = loft.to_head(loft.point(S, T if sx > 0 else np.pi - T)).reshape(-1, 3)
        f[sx] = LinearNDInterpolator(q[:, 1:], q[:, 0])
    return lambda sx, y, z: f[sx](np.stack(np.broadcast_arrays(y, z), -1))


def skin_x(loft, sx, y, z):
    """The skin's sideways position at head (y, z) on side sx, or None."""
    xs = np.linspace(0.048, 0.003, 90) * sx
    s_here = np.clip(loft.eye_s - z, 0, loft.S)
    c = loft.to_head(loft.center(np.array(s_here)))
    rad = loft.radius_f(s_here)
    inside = ((xs - c[0]) / rad[0]) ** 2 + ((y - c[1]) / (rad[1] if y > c[1] else rad[2])) ** 2 < 1
    return xs[np.argmax(inside)] if inside.any() else None


def bristles(loft, seed=3):
    """Fine bristles over the bare lores and a fringe that laps the root of the bill."""
    rng = np.random.default_rng(seed)
    b = Builder()
    # fine down over the lores, round the eye and along the brow, laid on the skin as it is shaped there
    n = 9000
    s = loft.eye_s + np.where(rng.random(n) < 0.22, rng.uniform(-0.0475, -0.034, n), rng.uniform(-0.047, 0.022, n))
    th = np.where(rng.random(n) < 0.5, 0.0, np.pi) + rng.uniform(-0.85, 1.05, n)
    th = np.where(np.cos(th) < 0, np.pi - (th - np.pi), th)
    s = np.maximum(s, 0.0005)
    P0, N0 = loft.point(s, th), loft.normal(s, th)
    q = loft.to_head(P0)
    z, y = q[:, 2], q[:, 1]
    gap = np.hypot(z - 0.0012, y * 1.04) - 0.0117
    keep = (gap > np.where(y > 0.0062, -0.0034, 0.0)) & (y > gape_y(z) + 0.0030) & (y < 0.0235) & (np.abs(q[:, 0]) > 0.006)
    fwd = loft.R[2]
    for i in np.nonzero(keep)[0]:
        sx = np.sign(q[i, 0])
        lore = smoothstep(0.004, 0.016, z[i]) * smoothstep(0.0125, 0.0070, y[i] + 0.13 * z[i])
        dark = rng.random() < 0.05
        L = rng.uniform(0.0050, 0.0090) * float(np.clip(0.35 + gap[i] / 0.009, 0.35, 1.0))
        away = np.array((0.0, y[i], z[i])) / max(np.hypot(y[i], z[i]), 1e-6)     # off the eye, then back along the head
        near = float(np.exp(-(gap[i] / 0.004) ** 2)) * 0.8
        t = away @ loft.R * near + fwd * -(1 - 0.55 * near) - loft.R[1] * rng.uniform(0.0, 0.30)
        t = norm(t - N0[i] * (t @ N0[i]) + N0[i] * rng.uniform(0.03, 0.16) + rng.normal(0, 0.10, 3))
        pale = lin(214, 206, 186) * lore + lin(186, 170, 142) * (1 - lore)
        tone = lin(96, 82, 64) if dark else pale * (0.78 + 0.34 * smoothstep(-0.02, 0.012, -y[i]))
        F.card(b, P0[i] + N0[i] * 0.0002 + t * np.linspace(0, L, 4)[:, None], np.tile(N0[i], (4, 1)),
               0.00035 if dark else rng.uniform(0.0007, 0.0011), "hackle", tone * rng.uniform(0.72, 1.15), camber=0.1, nv=3)
    # small feathers lapping over the corner of the mouth
    for sx in (1, -1):
        for _ in range(70):
            z = rng.uniform(-0.010, 0.034)
            y = gape_y(z) - rng.uniform(0.0036, 0.0085)
            x = skin_x(loft, sx, y, z)
            if x is None:
                continue
            L = rng.uniform(0.006, 0.011)
            d = norm((sx * rng.uniform(0.0, 0.2), rng.uniform(-0.55, -0.2), -1.0))
            spine = loft.to_world(np.array((x + sx * 0.0006, y, z)) + d * np.linspace(0, L, 4)[:, None])
            F.card(b, spine, np.tile(norm((sx, 0.15, 0.0)) @ loft.R, (4, 1)), 0.0011, "hackle",
                   lin(184, 158, 116) * rng.uniform(0.75, 1.15), camber=0.1, nv=3)
    # the corners of the mouth run out under the cheek: feathers lap them from both sides, more and more toward the end
    n = 9000
    s = loft.eye_s + rng.uniform(-0.036, 0.018, n)
    left = rng.random(n) < 0.5
    th = np.where(left, 0.0, np.pi) + np.where(left, 1, -1) * rng.uniform(-1.35, -0.25, n)
    P0, N0 = loft.point(s, th), loft.normal(s, th)
    q = loft.to_head(P0)
    z, y = q[:, 2], q[:, 1]
    off = y - gape_y(z)
    bare = 0.0036 * smoothstep(0.001, 0.016, z)               # half height of the skin left showing
    keep = (np.abs(off) > bare) & (np.abs(off) < bare + 0.0042) & (z > -0.016) & (z < 0.033)
    for i in np.nonzero(keep)[0]:
        L = rng.uniform(0.0050, 0.0095) * (1 - 0.35 * smoothstep(0.004, 0.02, z[i]))
        t = -loft.R[2] - loft.R[1] * (0.30 + 0.16 * np.sign(off[i]) * rng.random())
        t = norm(t - N0[i] * (t @ N0[i]) + N0[i] * rng.uniform(0.02, 0.10) + rng.normal(0, 0.07, 3))
        F.card(b, P0[i] + N0[i] * 0.0013 + t * np.linspace(0, L, 4)[:, None], np.tile(N0[i], (4, 1)),
               rng.uniform(0.0008, 0.0013), "hackle", lin(204, 190, 164) * rng.uniform(0.62, 1.12), camber=0.15, nv=3)
    # the fringe where feathers meet the bill
    n = 560
    s = rng.uniform(0.0055, 0.0125, n)
    th = rng.uniform(0, 2 * np.pi, n)
    base = loft.point(s, th)
    N = loft.normal(s, th)
    f = loft.R[2]
    for i in range(n):
        L = rng.uniform(0.0035, 0.0080)
        forward = rng.random() < 0.04
        d = f * (0.8 if forward else -1.0) + N[i] * rng.uniform(0.02, 0.12)
        d = norm(d + rng.normal(0, 0.12, 3))
        spine = base[i] + N[i] * 0.0004 + d * np.linspace(0, L, 4)[:, None]
        tone = lin(184, 160, 120) if np.sin(th[i]) < 0.4 else lin(164, 138, 102)
        F.card(b, spine, np.tile(N[i], (4, 1)), rng.uniform(0.0004, 0.0008), "hackle",
               tone * rng.uniform(0.75, 1.15), camber=0.1, nv=3)
    return b
