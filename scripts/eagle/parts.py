"""The hard and bare parts: beak, eyes, lids, tarsi, toes, talons."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from body import EYE_X, gape_y, true_skin
from geo import Builder, Curve, fbm, lin, linear_to_srgb, noise, norm, smoothstep, srgb_to_linear, tube

KEYS = [0.0, 0.2, 0.45, 0.65, 0.8, 0.92, 1.0]
SIZE = 0.87  # the whole bill, about its root
ROOT = np.array((0.008, -0.002))
AHEAD = np.array((0.0290, 0.0015))  # how far in front of the eyes it is set
DRAWN = 1.07  # the size the colours below were painted at
# side profiles in head coordinates (z, y), traced from a photograph of an adult
def _bill(points, keys=None):
    return Curve(ROOT + AHEAD + (np.array(points) - ROOT) * SIZE, keys)


def _drawn(z, y):
    """Head coordinates on the bill, in the frame its colours and nostril are drawn in."""
    k = DRAWN / SIZE
    return (z - AHEAD[0] - ROOT[0]) * k + ROOT[0], (y - AHEAD[1] - ROOT[1]) * k + ROOT[1]


UP_TOP = _bill([(0.0070, 0.0215), (0.0290, 0.0232), (0.0500, 0.0212), (0.0655, 0.0140), (0.0760, 0.0030),
                (0.0813, -0.0095), (0.0800, -0.0225)], KEYS)
UP_EDGE = _bill([(0.0010, -0.0170), (0.0180, -0.0118), (0.0400, -0.0083), (0.0580, -0.0068), (0.0690, -0.0090),
                 (0.0762, -0.0158), (0.0800, -0.0225)], KEYS)
UP_WIDE = Curve(np.array([0.0172, 0.0140, 0.0111, 0.0090, 0.0070, 0.0045, 0.0007])[:, None] * SIZE, KEYS)
# the lower mandible closes up inside the upper one
LOW_TOP = _bill([(0.0010, -0.0164), (0.0180, -0.0110), (0.0400, -0.0075), (0.0530, -0.0063), (0.0622, -0.0080)])
LOW_BOT = _bill([(0.0010, -0.0305), (0.0180, -0.0270), (0.0400, -0.0205), (0.0530, -0.0160), (0.0622, -0.0108)])
LOW_WIDE = Curve(np.array([0.0150, 0.0120, 0.0092, 0.0062, 0.0014])[:, None] * SIZE)

NOSTRIL = (0.0295, 0.0092)  # z, y


def _nostril(z, y):
    """0..1: how far inside the slanted oval of the nostril."""
    c, s = np.cos(np.radians(48)), np.sin(np.radians(48))
    z, y = _drawn(z, y)
    du, dv = z - NOSTRIL[0], y - NOSTRIL[1]
    u, v = du * c - dv * s, du * s + dv * c
    return np.exp(-(((u / 0.0050) ** 2 + (v / 0.0017) ** 2) ** 2))


def upper_points(a, q):
    """a: along 0..1, q: across -1..1 (edge, ridge, edge) -> head coordinates."""
    T, B, w = UP_TOP.at(a), UP_EDGE.at(a), UP_WIDE.at(a)[..., 0]
    al = q * np.pi / 2
    blend = np.abs(np.cos(al)) ** 0.78
    x = w * np.sign(q) * np.abs(np.sin(al)) ** 0.82
    x = x * (1 - 0.10 * smoothstep(0.82, 1.0, np.abs(q)))
    zy = B + (T - B) * blend[..., None]
    z, y = zy[..., 0], zy[..., 1]
    x = x - np.sign(q) * 0.0034 * _nostril(z, y)
    return np.stack([x, y, z], -1)


def beak_textures(upper=True, size=768):
    """Albedo and roughness for one mandible, in (q, a) texture space."""
    a = (np.arange(size) + 0.5) / size
    q = (np.arange(size) + 0.5) / size * 2 - 1
    A, Q = np.meshgrid(a, q, indexing="ij")
    top, edge = (UP_TOP, UP_EDGE) if upper else (LOW_BOT, LOW_TOP)
    blend = np.abs(np.cos(Q * np.pi / 2)) ** 0.78
    zy = edge.at(A) + (top.at(A) - edge.at(A)) * blend[..., None]
    real = zy[..., 0], zy[..., 1]
    z, y = _drawn(*real)
    P = np.stack([Q * 0.012, y, z], -1)

    def col(c):
        return srgb_to_linear(np.array(c) / 255.0)

    def mix(base, c, w):
        return base * (1 - w[..., None]) + col(c) * w[..., None]

    img = np.broadcast_to(col((216, 176, 70)), z.shape + (3,)).copy()
    img = mix(img, (226, 192, 98), smoothstep(0.036, 0.052, z))
    img = mix(img, (224, 208, 160), smoothstep(0.058, 0.076, z))
    img = mix(img, (150, 130, 102), smoothstep(0.0775, 0.0815, z) * smoothstep(0.002, -0.016, y))
    rough = np.full(z.shape, 0.27)
    if upper:
        cut = 0.0300 + 0.0105 * blend
        cere = smoothstep(cut + 0.0012, cut - 0.0012, z)
        img = mix(img, (212, 172, 62), cere)
        img = mix(img, (176, 130, 40), np.exp(-((z - cut) / 0.0007) ** 2) * 0.7)
        rough = rough + 0.28 * cere
        # grain of the cere
        img = img * (1 + (0.16 * noise(P, 0.0009, 4) + 0.10 * noise(P, 0.0026, 8)) * cere)[..., None]
        n = _nostril(*real)
        img = mix(img, (44, 30, 14), smoothstep(0.25, 0.75, n))
        img = mix(img, (236, 196, 90), np.exp(-((n - 0.14) / 0.09) ** 2) * 0.5)
        # the cutting edge and the corner of the mouth
        img = mix(img, (128, 92, 44), smoothstep(0.90, 0.975, np.abs(Q)) * smoothstep(0.022, 0.040, z))
        img = mix(img, (208, 170, 68), smoothstep(0.80, 0.92, np.abs(Q)) * smoothstep(0.040, 0.020, z))
    else:
        img = mix(img, (150, 106, 40), smoothstep(0.90, 0.985, np.abs(Q)) * smoothstep(0.022, 0.040, z))
        rough = rough + 0.1 * smoothstep(0.03, 0.01, z)
    streak = fbm(np.stack([Q * 0.02, y * 0.35, z * 0.09], -1), 0.0016, 3, 2)
    img = img * (1 + 0.07 * streak + 0.045 * noise(P, 0.0045, 12))[..., None]
    albedo = (linear_to_srgb(img) * 255 + 0.5).astype(np.uint8)
    rmap = np.zeros(z.shape + (3,), np.uint8)
    rmap[..., 1] = (np.clip(rough, 0, 1) * 255).astype(np.uint8)
    rmap[..., 0] = rmap[..., 2] = rmap[..., 1]
    return albedo, rmap


def beak(loft):
    """-> upper mandible, lower mandible (UVs in (q, a) space)."""
    na, nq = 90, 49
    a = np.linspace(0, 1, na)
    q = np.linspace(-1, 1, nq)
    A, Q = np.meshgrid(a, q, indexing="ij")
    up = Builder()
    P = loft.to_world(upper_points(A, Q))
    uv = np.stack([(Q + 1) / 2, A], -1)
    axis = loft.to_world(np.stack([np.zeros(na), (UP_TOP.at(a)[:, 1] + UP_EDGE.at(a)[:, 1]) / 2,
                                   (UP_TOP.at(a)[:, 0] + UP_EDGE.at(a)[:, 0]) / 2], 1))
    up.grid(P, uv, outward=P - axis[:, None, :])

    # the roof of the mouth, so nothing shows through
    def roof(curve_top, curve_edge, wide, lift, builder, sign):
        qq = np.linspace(-1, 1, 11)
        T, B, w = curve_top.at(a), curve_edge.at(a), wide.at(a)[:, 0]
        zy = B[:, None, :] + (T - B)[:, None, :] * (lift * (1 - qq ** 2))[None, :, None]
        x = (w * 0.9)[:, None] * qq[None, :]
        Pr = loft.to_world(np.stack([x, zy[..., 1], zy[..., 0]], -1))
        builder.grid(Pr, np.stack(np.broadcast_arrays((qq[None, :] + 1) / 2, a[:, None]), -1),
                     outward=np.broadcast_to(loft.R[1] * sign, Pr.shape))

    roof(UP_TOP, UP_EDGE, UP_WIDE, 0.16, up, -1.0)

    low = Builder()
    al = Q * np.pi / 2
    T, B, w = LOW_TOP.at(A), LOW_BOT.at(A), LOW_WIDE.at(A)[..., 0]
    blend = np.abs(np.cos(al)) ** 0.7
    zy = T + (B - T) * blend[..., None]
    x = w * np.sign(Q) * np.abs(np.sin(al)) ** 0.8
    P = loft.to_world(np.stack([x, zy[..., 1], zy[..., 0]], -1))
    axis = loft.to_world(np.stack([np.zeros(na), (LOW_TOP.at(a)[:, 1] + LOW_BOT.at(a)[:, 1]) / 2,
                                   (LOW_TOP.at(a)[:, 0] + LOW_BOT.at(a)[:, 0]) / 2], 1))
    low.grid(P, uv, outward=P - axis[:, None, :])
    roof(LOW_BOT, LOW_TOP, LOW_WIDE, 0.10, low, 1.0)
    return up, low


# ------------------------------------------------------------------ eyes
EYE_R = 0.0108


def gaze(sx):
    g = norm((sx * 0.90, -0.02, 0.44))
    e1 = norm(np.cross((0.0, 1.0, 0.0), g))
    e2 = np.cross(g, e1)
    return g, e1, e2


def eyes(loft):
    b = Builder()
    nb, nf = 40, 72
    beta = np.linspace(1e-3, np.radians(88), nb)
    phi = np.linspace(0, 2 * np.pi, nf, endpoint=False)
    for sx in (1, -1):
        g, e1, e2 = gaze(sx)
        B_, F_ = np.meshgrid(beta, phi, indexing="ij")
        ring = e1 * np.cos(F_)[..., None] + e2 * np.sin(F_)[..., None]
        d = g * np.cos(B_)[..., None] + ring * np.sin(B_)[..., None]
        bulge = 1 + 0.055 * smoothstep(np.radians(48), np.radians(20), B_)
        centre = np.array((sx * EYE_X, 0.0, 0.0))
        P = loft.to_world(centre + d * (EYE_R * bulge)[..., None])
        s = np.sin(beta) / np.sin(np.radians(55))
        phi_c = np.linspace(0, 2 * np.pi, nf + 1)
        uv = np.stack([0.5 + 0.5 * s[:, None] * np.cos(phi_c)[None, :],
                       0.5 + 0.5 * s[:, None] * np.sin(phi_c)[None, :]], -1)
        b.grid(P, uv, outward=d @ loft.R, wrap=True)
    return b


def iris_texture(size=512):
    yy, xx = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    r = np.hypot(xx, yy)
    th = np.arctan2(yy, xx)
    P = np.stack([np.cos(th) * 1.0, np.sin(th) * 1.0, r * 0.12], -1)
    iris_r, pupil_r = 0.83, 0.39

    def col(c):
        return srgb_to_linear(np.array(c) / 255.0)

    def mix(base, c, w):
        return base * (1 - w[..., None]) + col(c) * w[..., None]

    img = np.broadcast_to(col((92, 68, 40)), r.shape + (3,)).copy()
    inside = smoothstep(iris_r + 0.012, iris_r - 0.012, r)
    iris = np.broadcast_to(col((198, 158, 72)), r.shape + (3,)).copy()
    iris = mix(iris, (220, 192, 112), smoothstep(0.64, 0.42, r))
    iris = mix(iris, (146, 106, 46), smoothstep(0.62, 0.82, r))
    fibre = fbm(P, 0.09, 3, 21)
    fleck = fbm(np.stack([xx, yy, r], -1), 0.05, 3, 33)
    iris = iris * (1 + 0.30 * fibre + 0.20 * fleck)[..., None]
    iris = mix(iris, (84, 52, 14), np.exp(-((r - iris_r) / 0.035) ** 2) * 0.9)
    iris = mix(iris, (120, 78, 20), np.exp(-((r - pupil_r - 0.012) / 0.018) ** 2) * 0.7)
    img = img * (1 - inside[..., None]) + iris * inside[..., None]
    pupil = smoothstep(pupil_r + 0.012, pupil_r - 0.012, r + 0.006 * fbm(P, 0.2, 2, 5))
    img = mix(img, (5, 4, 4), pupil)
    # the upper lid's shade
    img = img * (1 - 0.42 * smoothstep(0.12, 0.78, yy))[..., None]
    return (linear_to_srgb(img) * 255 + 0.5).astype(np.uint8)


def lids(loft):
    """The bare rim round each eye, heavier along the top."""
    b = Builder()
    phi = np.linspace(-0.2, 2 * np.pi + 0.2, 90)
    for sx in (1, -1):
        g, e1, e2 = gaze(sx)
        # e1 points to the back on one side and the front on the other; e2 is up on both
        up = np.sin(phi)
        a = 0.0094
        bb = np.where(up > 0, 0.0070, 0.0082)
        centre = np.array((sx * EYE_X, 0.0, 0.0))
        path = (centre + g * 0.0070 + e1 * (a * np.cos(phi))[:, None] + e2 * (bb * up)[:, None])
        radii = 0.00095 + 0.00085 * smoothstep(0.1, 0.9, up)
        c = np.where((up > 0.25)[:, None], lin(46, 38, 30), lin(112, 94, 54))
        tube(b, loft.to_world(path), radii, c, n=10, up=g @ loft.R, cap=False)
    gape(b, loft)
    return b


def gape(b, loft):
    """The bare yellow corners of the mouth. They come out of the edge of the bill, thin out toward the back and sink
    under the cheek feathers below the eye; the slit closes before the skin round it ends."""
    z = np.linspace(-0.0085, 0.0530, 92)
    keys = np.linspace(0, 1, 200)
    edge = UP_EDGE.at(keys)
    back = smoothstep(-0.0085, 0.020, z)                      # 0 at the far corner, 1 where it is full
    front = smoothstep(0.0445, 0.0530, z)                     # 1 sunk into the edge of the bill
    slit = smoothstep(0.0040, 0.0150, z)
    skin = true_skin(loft)
    for sx in (1, -1):
        x = skin(sx, gape_y(z), z)
        ok = ~np.isnan(x)
        x = np.interp(z, z[ok], np.abs(x[ok]))
        bill = np.interp(z, edge[:, 0], UP_WIDE.at(keys)[:, 0] * 0.91)
        x = np.where(z > 0.0455, bill, np.maximum(x + 0.0002, bill * smoothstep(0.030, 0.036, z)))
        x = gaussian_filter(x, 3.0, mode="nearest")
        x = x - 0.0026 * (1 - smoothstep(-0.0085, 0.010, z)) - 0.0030 * front
        line = np.stack([x * sx, gape_y(z), z], 1)
        out = np.array((sx, 0.0, 0.0))
        for lift, rad, tone in ((0.0017, 0.0020, 1.0), (-0.0017, 0.0023, 0.92)):
            path = line.copy()
            path[:, 1] += lift * (0.10 + 0.90 * slit)         # the two lips run together at the corner
            grain = 1 + 0.14 * noise(path, 0.0013, 5) + 0.12 * noise(path, 0.005, 6)
            col = lin(168, 150, 116) * (1 - back[:, None]) + lin(208, 170, 68) * tone * back[:, None]
            tube(b, loft.to_world(path), rad * (0.12 + 0.88 * back) * (1 - 0.35 * front), col * grain[:, None], n=14, squash=0.42, up=loft.R[1])
        open_ = z > 0.0040
        tube(b, loft.to_world((line + out * 0.0005)[open_]), 0.00062 * np.maximum(slit[open_], 0.05), lin(58, 38, 22), n=8,
             up=loft.R[1])


# ------------------------------------------------------------------ feet
def scale_maps(size=512, cells=(9, 12), seed=7):
    """Normal and albedo shading of overlapping scales (u round the limb, v along it)."""
    rng = np.random.default_rng(seed)
    nu, nv = cells
    v, u = (np.mgrid[0:size, 0:size] + 0.5) / size
    cu, cv = u * nu, v * nv
    best = np.full(u.shape, 9.0)
    second = np.full(u.shape, 9.0)
    owner = np.zeros(u.shape)
    jit = rng.uniform(-0.28, 0.28, (nv, nu, 2))
    tone = rng.uniform(-1, 1, (nv, nu))
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            j = np.floor(cv).astype(int) + dj
            i = np.floor(cu - 0.5 * (j % 2)).astype(int) + di
            px = i + 0.5 + 0.5 * (j % 2) + jit[j % nv, i % nu, 0]
            py = j + 0.5 + jit[j % nv, i % nu, 1]
            d = np.hypot((cu - px) * 1.0, (cv - py) * 1.15)
            closer = d < best
            second = np.where(closer, best, np.minimum(second, d))
            owner = np.where(closer, tone[j % nv, i % nu], owner)
            best = np.minimum(best, d)
    border = np.clip((second - best) / 0.30, 0, 1)
    height = np.sqrt(border) * (1 - 0.35 * best ** 2)
    gy, gx = np.gradient(height)
    n = norm(np.stack([-gx * 14, -gy * 14, np.ones_like(gx)], -1))
    normal = ((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)
    shade = np.clip((0.55 + 0.45 * border) * (1 + 0.10 * owner), 0, 1)
    albedo = (linear_to_srgb(np.repeat(shade[..., None], 3, 2)) * 255 + 0.5).astype(np.uint8)
    return albedo, normal


PLATES = 7  # across the top of a toe, to each turn of the texture


def toe_maps(size=512):
    """Once round the limb: plates across the top (u = 0.25), small round scales elsewhere."""
    small_a, _ = scale_maps(size, cells=(22, 16), seed=9)
    small = (small_a[..., 0] / 255.0) ** 1.6
    v, u = (np.mgrid[0:size, 0:size] + 0.5) / size
    top = smoothstep(0.09, 0.14, u) * smoothstep(0.41, 0.36, u)
    # broad plates, each rising toward its free edge and lapping the next
    phase = v * PLATES + 3.0 * (u - 0.25) ** 2 * PLATES / 8 + 0.06 * np.sin(u * 40)
    frac = phase - np.floor(phase)
    plate = (0.35 + 0.65 * frac ** 0.8) * smoothstep(1.0, 0.90, frac) * smoothstep(0.0, 0.06, frac + 0.02)
    height = small * 0.8 * (1 - top) + (0.25 + 0.85 * plate) * top
    gy, gx = np.gradient(height)
    n = norm(np.stack([-gx * 13, -gy * 13, np.ones_like(gx)], -1))
    normal = ((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)
    rng = np.random.default_rng(2)
    mottle = gaussian_filter(rng.standard_normal((size, size)), 9, mode="wrap")
    shade = np.clip((0.42 + 0.58 * np.clip(height, 0, 1)) * (1 + 1.3 * mottle), 0, 1)
    albedo = (linear_to_srgb(np.repeat(shade[..., None], 3, 2)) * 255 + 0.5).astype(np.uint8)
    return albedo, normal


def _resample(path, radii, n=44, knuckles=0.13, joints=3, plates=None):
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    s = np.linspace(0, d[-1], n)
    p = Curve(path, d / d[-1]).at(s / d[-1])
    r = np.interp(s, d, radii)
    r = r * (1 + knuckles * np.cos(s / d[-1] * np.pi * 2 * joints) ** 4)
    if plates:  # the plates stand up off the toe as well as shading it
        f = s / plates - np.floor(s / plates)
        r = r * (1 + 0.055 * (f - 0.5) * smoothstep(1.0, 0.88, f))
    return p, r


def feet(stance=((0.047, 0.030, 0.000, 0.0), (-0.047, 0.030, 0.004, 0.0)), tuck=False):
    """-> skin (toes and tarsi), talons. stance: x, y, z, yaw of each foot."""
    skin, claws = Builder(), Builder()
    yellow = lin(222, 182, 74)
    for k, (fx, fy, fz, fyaw) in enumerate(stance):
        sx = 1 if fx > 0 else -1
        F0 = np.array((fx, fy, fz))
        tarsus = np.array([F0 + (0, -0.006, 0.002), F0 + (0, 0.004, 0.000), F0 + (-sx * 0.002, 0.045, -0.012),
                           F0 + (-sx * 0.007, 0.105, -0.026)])
        p, r = _resample(tarsus, [0.0125, 0.0135, 0.0120, 0.0145], knuckles=0.02)
        tube(skin, p, r, yellow, n=22, up=(0, 0, 1), uv_scale=(1.0, 1.0 / 0.032))
        #        yaw (deg, + outward), reach points (forward, down), radii, talon length
        toes = [
            (2.0, [(0.004, 0.000), (0.025, -0.013), (0.047, -0.020), (0.061, -0.021)],
             [0.0112, 0.0100, 0.0086, 0.0070], 1.00),
            (-36.0, [(0.004, 0.000), (0.020, -0.012), (0.036, -0.020), (0.045, -0.021)],
             [0.0110, 0.0098, 0.0086, 0.0072], 1.08),
            (38.0, [(0.004, 0.000), (0.021, -0.013), (0.040, -0.021), (0.052, -0.022)],
             [0.0104, 0.0090, 0.0076, 0.0062], 0.90),
            (186.0, [(0.004, -0.002), (0.020, -0.015), (0.033, -0.021)],
             [0.0112, 0.0100, 0.0082], 1.18),
        ]
        for yaw, reach, radii, claw in toes:
            a = np.radians(sx * yaw) + fyaw
            fwd = np.array((np.sin(a), 0.0, np.cos(a)))
            if tuck:  # curled, trailing on down the leg
                pts = np.array([F0 + fwd * (f * 0.34) + (0, h * 0.5 - f * 0.78, 0) for f, h in reach])
                fwd = norm(pts[-1] - pts[-2])
            else:
                pts = np.array([F0 + fwd * f + (0, h, 0) for f, h in reach])
            p, r = _resample(np.vstack([pts, pts[-1] + fwd * 0.0035]), list(radii) + [radii[-1] * 0.62], knuckles=0.075, joints=len(reach) - 1, n=110,
                             plates=0.028 / PLATES)
            tube(skin, p, r, yellow * (1.0 + 0.1 * noise(p, 0.01, 2))[:, None], n=24, uv_scale=(1.0, 1.0 / 0.028))
            end, rad = pts[-1], radii[-1]
            L = 0.027 * claw
            arc = np.array([end - fwd * 0.003 + (0, 0.0008, 0), end + fwd * L * 0.40 + (0, 0.0026, 0),
                            end + fwd * L * 0.78 + (0, -0.0035, 0), end + fwd * L * 0.97 + (0, -0.0125, 0),
                            end + fwd * L * 0.98 + (0, -0.0200 * claw, 0)])
            p, r = _resample(arc, [rad * 1.02, rad * 0.74, rad * 0.46, rad * 0.24, 0.0003], knuckles=0.0)
            base = smoothstep(0.30, 0.0, np.linspace(0, 1, len(p)))[:, None]
            tube(claws, p, r, lin(20, 16, 14) * (1 - base) + lin(96, 76, 44) * base, n=14, squash=0.74, cap=False)
    return skin, claws
