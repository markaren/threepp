"""Proportions of the panther chameleon, in the pose it is sculpted in (the bind pose).

Unit: one unit is the head-to-hip scale of the reference side view (100 px of it). x runs toward the snout, y up, z to
the animal's left. The trunk is level, the tail straight out behind, the legs out to the sides with the feet closed
round an imaginary branch, so nothing that has to move apart later is fused together.
"""
from __future__ import annotations

import numpy as np

# x, top, bottom, half width, keel (how sharply the back narrows toward the midline)
TRUNK = np.array([
    (1.42, 1.290, 0.470, 0.240, 0.10),
    (1.25, 1.335, 0.410, 0.249, 0.20),
    (1.05, 1.365, 0.320, 0.242, 0.38),
    (0.75, 1.420, 0.215, 0.252, 0.52),
    (0.40, 1.460, 0.165, 0.272, 0.58),
    (0.00, 1.430, 0.150, 0.280, 0.58),
    (-0.40, 1.320, 0.160, 0.268, 0.54),
    (-0.80, 1.130, 0.200, 0.240, 0.46),
    (-1.10, 0.965, 0.245, 0.220, 0.36),
    (-1.40, 0.840, 0.290, 0.209, 0.26),
    (-1.75, 0.755, 0.335, 0.191, 0.18),
    (-2.20, 0.700, 0.385, 0.154, 0.12),
    (-2.80, 0.655, 0.435, 0.108, 0.08),
    (-3.40, 0.625, 0.470, 0.077, 0.05),
    (-4.00, 0.600, 0.496, 0.052, 0.00),
    (-4.60, 0.580, 0.518, 0.031, 0.00),
    (-4.90, 0.570, 0.530, 0.020, 0.00),
])[::-1]

# x, top, bottom, half width
HEAD = np.array([
    (1.06, 1.270, 0.430, 0.235),
    (1.20, 1.335, 0.400, 0.288),
    (1.35, 1.355, 0.402, 0.330),
    (1.50, 1.325, 0.435, 0.338),
    (1.70, 1.245, 0.505, 0.296),
    (1.90, 1.160, 0.585, 0.240),
    (2.10, 1.085, 0.665, 0.190),
    (2.28, 1.022, 0.735, 0.148),
    (2.40, 0.985, 0.785, 0.112),
    (2.47, 0.955, 0.825, 0.074),
])

# the beaded ridge: snout tip, over the eye, up to the back of the casque (left side; mirrored)
RIDGE = np.array([
    (2.492, 0.996, 0.030), (2.430, 1.022, 0.074), (2.280, 1.070, 0.126), (2.100, 1.132, 0.166),
    (1.930, 1.222, 0.204), (1.760, 1.316, 0.228), (1.600, 1.360, 0.226), (1.450, 1.394, 0.196),
    (1.320, 1.432, 0.138), (1.215, 1.448, 0.060), (1.180, 1.450, 0.000),
])
# the low crest in the middle of the casque
PARIETAL = np.array([(1.185, 1.452, 0.0), (1.38, 1.425, 0.0), (1.58, 1.360, 0.0), (1.80, 1.270, 0.0)])

EYE = np.array([1.742, 1.062, 0.252])
EYE_R = 0.172
SOCKET_R = 0.178

# the mouth line, x -> y (left side)
MOUTH = np.array([(1.30, 0.700), (1.42, 0.752), (1.60, 0.800), (1.85, 0.838), (2.10, 0.860), (2.35, 0.874), (2.52, 0.880)])

BRANCH_R = 0.125                 # the branch the feet are sculpted round
TOE_R = 0.043

# joints of the left legs
LEGS = {
    "front": dict(root=(0.80, 0.600, 0.200), mid=(0.60, 0.300, 0.700), end=(0.84, -0.130, 0.760),
                  r=(0.150, 0.112, 0.078), outer=2, inner=3, heel=0.02),
    "hind": dict(root=(-1.02, 0.520, 0.150), mid=(-0.74, 0.220, 0.640), end=(-1.04, -0.230, 0.720),
                 r=(0.175, 0.118, 0.080), outer=3, inner=2, heel=-0.02),
}
GRIP_DROP = 0.215                # the branch axis lies this far under the ankle joint

# spine joints, tail base to head; a bone runs between neighbours
SPINE_X = np.array([-1.30, -0.85, -0.40, 0.05, 0.50, 0.92, 1.22])
TAIL_X = -1.30 - 3.58 * (1 - (1 - np.linspace(0, 1, 45)) ** 1.30)      # joints closer together where it winds tighter
TOTAL = (-4.90, 2.52)


def profile(x):
    """(centre y, half height, half width) of the trunk and tail."""
    t = np.interp(x, TRUNK[:, 0], TRUNK[:, 1])
    b = np.interp(x, TRUNK[:, 0], TRUNK[:, 2])
    return 0.5 * (t + b), 0.5 * (t - b), np.interp(x, TRUNK[:, 0], TRUNK[:, 3])


def spine_y(x):
    """Height of the bones: high under the back in the trunk, through the middle of the tail."""
    c, h, _ = profile(x)
    return c + 0.35 * h * np.clip((np.asarray(x) + 1.7) / 0.9, 0, 1) * np.clip((1.45 - np.asarray(x)) / 0.5, 0, 1)


def toe_arcs(leg: str):
    """Per toe: (bundle, points, radii) of the left foot. The bundle is +1 for the outer toes, -1 for the inner."""
    L = LEGS[leg]
    c = np.array(L["end"]) - (0, GRIP_DROP, 0)
    rr = BRANCH_R + TOE_R * 0.92
    out = []
    for bundle, count in ((1, L["outer"]), (-1, L["inner"])):
        for i in range(count):
            k = i - (count - 1) / 2
            a = np.radians(np.linspace(74, -24 + 7 * abs(k), 6))
            spread = k * 0.066 * (0.72 + 0.42 * np.linspace(0, 1, 6))
            pts = np.stack([c[0] + L["heel"] + spread, c[1] + rr * np.sin(a), c[2] + bundle * rr * np.cos(a)], 1)
            out.append((bundle, pts, np.linspace(TOE_R * 1.10, TOE_R * 0.80, 6)))
    return out


def spines():
    """The saw of soft spines along the back and tail, and the smaller one under the throat: (base, tip, radius)."""
    rng = np.random.default_rng(8)
    out = []
    x = 1.02
    while x > -3.6:
        c, h, w = profile(x)
        f = np.clip((x + 3.9) / 3.2, 0.12, 1.0)
        size = 0.066 * f * (0.78 + 0.40 * rng.random())
        top = c + h
        out.append(((x, top - 0.016, 0.0), (x - 0.55 * size, top + size, rng.normal(0, 0.004)), 0.0300 * f ** 0.7))
        x -= 0.047 * f ** 0.6 + 0.005
    for x in np.arange(2.16, 0.95, -0.058):
        b = np.interp(x, HEAD[:, 0], HEAD[:, 2]) if x > 1.2 else np.interp(x, TRUNK[:, 0], TRUNK[:, 2])
        size = 0.050 * np.clip((x - 0.75) / 0.5, 0.3, 1) * (0.75 + 0.4 * rng.random())
        out.append(((x, b + 0.016, 0.0), (x - 0.30 * size, b - size - 0.006, rng.normal(0, 0.003)), 0.020))
    return out


def claws():
    """Per toe of the left feet: (points, radii), hooked round the branch."""
    out = []
    for leg in LEGS:
        for bundle, pts, rad in toe_arcs(leg):
            d = pts[-1] - pts[-2]
            d /= np.linalg.norm(d)
            inward = np.array([0, d[2], -d[1]]) * -bundle
            a = pts[-1] + d * rad[-1] * 0.45 - inward * rad[-1] * 0.30
            b = a + d * 0.032 + inward * 0.005
            c = b + d * 0.021 + inward * 0.016
            out.append((np.stack([a, b, c]), (0.0200, 0.0135, 0.0040)))
    return out
