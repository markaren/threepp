"""The skeleton: which bone moves which scale, and where the bones are for a given pose.

Bones are kept flat (each has its world transform), so a pose is one list of frames. A frame's x axis runs along the
bone; the same construction is used for the bind pose and for every pose, so twist carries over by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import cos, sin, sqrt

import numpy as np

import anatomy as A

N_SPINE = len(A.SPINE_X) - 1
N_TAIL = len(A.TAIL_X) - 1
HEAD = N_SPINE
TAIL0 = HEAD + 1
LEG0 = TAIL0 + N_TAIL
LEG_PARTS = ("upper", "lower", "foot", "out1", "out2", "in1", "in2")
LEG_NAMES = ("front+", "front-", "hind+", "hind-")           # + is the animal's left
COUNT = LEG0 + 4 * len(LEG_PARTS)
TOE_HINGE = np.radians(66.0), np.radians(24.0)               # where a bundle of toes bends, as angles round the branch


def cross(a, b):
    """np.cross for two plain 3-vectors, many times quicker."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def unit(a):
    a = np.asarray(a, float)
    return a / max(sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), 1e-12)


def rot(axis, a):
    x, y, z = unit(axis)
    c, s = cos(a), sin(a)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def frame(x, z):
    """Axes with x along x and z as near z as it can be."""
    x = unit(x)
    z = unit(np.asarray(z, float) - x * (x[0] * z[0] + x[1] * z[1] + x[2] * z[2]))
    out = np.empty((3, 3))
    out[:, 0], out[:, 1], out[:, 2] = x, cross(z, x), z
    return out


def quat(m):
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = [0.0] * 4
    q[i], q[j], q[k], q[3] = 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    return tuple(q)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=None)
def leg(name):
    """Joints of one leg in the bind pose."""
    L, side = A.LEGS[name[:-1]], 1.0 if name[-1] == "+" else -1.0
    m = np.array([1, 1, side])
    return dict(root=np.array(L["root"]) * m, mid=np.array(L["mid"]) * m, end=np.array(L["end"]) * m, side=side)


# --------------------------------------------------------------------------- #
# Bind pose
# --------------------------------------------------------------------------- #
def leg_frames(root, mid, end, foot_R, side, grip=(0.0, 0.0)):
    """Frames of the seven bones of a leg. grip opens the outer and inner toes (radians)."""
    n = unit(cross(mid - root, end - mid))
    out = [(frame(mid - root, n), root), (frame(end - mid, n), mid), (foot_R, end)]
    c = np.array([0, -A.GRIP_DROP, 0])
    r = A.BRANCH_R + A.TOE_R
    for bundle, open_ in zip((1, -1), grip):
        s = bundle * side                                    # the z side this bundle closes from
        R, o = foot_R, np.array(end, float)
        base = c
        for k, hinge in enumerate(TOE_HINGE):
            p = base + r * np.array([0, np.sin(hinge), s * np.cos(hinge)])
            turn = rot((1, 0, 0), -s * open_ * (0.75, 0.95)[k])
            if k == 0:
                R1, o1 = foot_R @ turn, o + foot_R @ p
                R, o, first = R1, o1, p
            else:
                o = o + R @ (p - first)
                R = R @ turn
            out.append((R, o))
    return out


@lru_cache(maxsize=None)
def bind():
    out = []
    for i in range(N_SPINE):
        a, b = A.SPINE_X[i], A.SPINE_X[i + 1]
        out.append((frame((b - a, A.spine_y(b) - A.spine_y(a), 0), (0, 0, 1)), np.array([a, A.spine_y(a), 0.0])))
    out.append((np.eye(3), np.array([A.SPINE_X[-1], A.spine_y(A.SPINE_X[-1]), 0.0])))
    for i in range(N_TAIL):
        a, b = A.TAIL_X[i], A.TAIL_X[i + 1]
        out.append((frame((b - a, A.spine_y(b) - A.spine_y(a), 0), (0, 0, -1)), np.array([a, A.spine_y(a), 0.0])))
    for n in LEG_NAMES:
        j = leg(n)
        out += leg_frames(j["root"], j["mid"], j["end"], np.eye(3), j["side"])
    return out


def weights(p, part):
    """Four (bone, weight) pairs per vertex, for points p of the bind pose and their distances to the body's parts."""
    n = len(p)
    W = np.zeros((n, COUNT), np.float32)
    x = p[:, 0]
    # spine and tail: blend between the middles of neighbouring bones
    mids = np.concatenate([0.5 * (A.TAIL_X[1:] + A.TAIL_X[:-1])[::-1], 0.5 * (A.SPINE_X[1:] + A.SPINE_X[:-1]), [1.42]])
    ids = np.concatenate([TAIL0 + np.arange(N_TAIL)[::-1], np.arange(N_SPINE), [HEAD]])
    k = np.clip(np.searchsorted(mids, x) - 1, 0, len(mids) - 2)
    t = np.clip((x - mids[k]) / (mids[k + 1] - mids[k]), 0, 1).astype(np.float32)
    row = np.arange(n)
    W[row, ids[k]] = 1 - t
    W[row, ids[k + 1]] += t
    # the casque overhangs the neck but belongs to the head
    h = (smooth(0.02, -0.05, part[:, 1] - part[:, 0]) * smooth(1.14, 1.22, x) * smooth(1.18, 1.34, p[:, 1])).astype(np.float32)
    W *= (1 - h)[:, None]
    W[:, HEAD] += h
    for li, name in enumerate(LEG_NAMES):
        j = leg(name)
        near = np.nonzero((np.sign(p[:, 2]) == j["side"]) & (np.minimum(part[:, 2], part[:, 3]) < 0.14)
                          & (np.abs(x - j["root"][0]) < 0.75))[0]
        q = p[near]
        up, low = j["mid"] - j["root"], j["end"] - j["mid"]
        s = (q - j["root"]) @ up / (up @ up)
        own = smooth(0.14, 0.0, np.minimum(part[near, 2], part[near, 3])) * smooth(-0.04, 0.62, s)
        own = np.maximum(own, smooth(0.54, 0.64, np.abs(q[:, 2])))
        knee = smooth(-0.10, 0.10, (q - j["mid"]) @ unit(unit(up) + unit(low)))
        ankle = smooth(0.075, -0.045, q[:, 1] - j["end"][1]) * knee
        c = j["end"] - (0, A.GRIP_DROP, 0)
        zz = (q[:, 2] - c[2]) * j["side"]
        a = np.arctan2(q[:, 1] - c[1], np.abs(zz))
        b1 = smooth(TOE_HINGE[0] + 0.20, TOE_HINGE[0] - 0.22, a) * (ankle > 0.5) * (q[:, 1] < j["end"][1] + 0.02)
        b2 = smooth(TOE_HINGE[1] + 0.24, TOE_HINGE[1] - 0.24, a) * b1
        w = np.zeros((len(near), 7), np.float32)
        w[:, 0], w[:, 1], w[:, 2] = 1 - knee, knee * (1 - ankle), ankle * (1 - b1)
        for m, off in ((zz >= 0, 3), (zz < 0, 5)):
            w[m, off], w[m, off + 1] = (ankle * (b1 - b2))[m], (ankle * b2)[m]
        W[near] *= (1 - own)[:, None].astype(np.float32)
        W[near, LEG0 + 7 * li:LEG0 + 7 * li + 7] += w * own[:, None].astype(np.float32)
    top = np.argpartition(-W, 4, axis=1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    return top.astype(np.float32), (w / w.sum(1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Posing
# --------------------------------------------------------------------------- #
@dataclass
class Foot:
    x: float                     # where along the branch it holds
    roll: float                  # degrees from the top of the branch, outward
    lift: float = 0.0            # distance off the branch
    open: float = 0.0            # 0 closed round it, 1 spread
    turn: float = 0.0            # degrees the toes trail (+) or lead (-) about the shin


@dataclass
class Pose:
    x: float = 0.0               # trunk along the branch
    y: float = 0.225             # its height over the bind pose
    z: float = 0.0
    pitch: float = 0.0           # degrees, snout up
    roll: float = 0.0
    bend: float = 0.0            # sideways bend of the trunk, degrees in all
    breath: float = 0.0          # -1..1
    head: tuple = (0.0, 0.0, 0.0)     # yaw (to its left), pitch, roll in degrees
    tail_droop: float = 34.0     # degrees below level at the base
    tail_side: float = 20.0      # degrees to its left
    tail_curl: float = 1.0       # 0 hanging loose, 1 a watch spring
    tail_sway: float = 0.0
    gaze: tuple = ((0.0, 0.0), (0.0, 0.0))     # left and right eye: degrees forward, degrees up
    feet: dict = field(default_factory=dict)


JOINTS = [np.array([x, A.spine_y(x), 0.0]) for x in A.SPINE_X]

# which way the elbows and knees point
POLE = {"front+": (-0.55, 0.10, 1.0), "front-": (-0.55, 0.10, -1.0), "hind+": (0.62, 0.22, 1.0), "hind-": (0.62, 0.22, -1.0)}


def watch_spring(start=0.30, gap=1.10):
    """How far each tail bone has turned when the tail is wound so that each turn just clears the next."""
    seg = np.abs(np.diff(A.TAIL_X))
    total, n = seg.sum(), 4000
    s = np.linspace(total, 0, n)                              # from the tip inward to the hips
    x = A.TAIL_X[0] - s
    thick = 2 * A.profile(x)[1] + 0.028 + 0.05 * np.clip((x + 4.2) / 3, 0, 1)
    R, th, out, ds = 0.050, 0.0, np.zeros(n), total / (n - 1)
    for i in range(n):
        k = 1.0 / R
        fade = smooth(start * 0.65, start * 1.5, s[i] / total)
        th += k * fade * ds
        R += thick[i] * gap / (2 * np.pi) * k * ds
        out[i] = th
    mid = np.cumsum(seg) - 0.5 * seg
    return out[-1] - np.interp(mid, s[::-1], out[::-1])


WIND = watch_spring()


def two_bone(root, end, l1, l2, pole):
    d = end - root
    n = np.linalg.norm(d)
    n = np.clip(n, abs(l1 - l2) + 1e-3, (l1 + l2) * 0.998)
    u = unit(d)
    a = (l1 * l1 - l2 * l2 + n * n) / (2 * n)
    h = np.sqrt(max(l1 * l1 - a * a, 0.0))
    v = unit(np.asarray(pole, float) - u * np.dot(pole, u))
    return root + u * a + v * h, root + u * n


def solve(pose: Pose, branch):
    """Frames (R, origin, scale) of every bone. branch(x) -> (point on its axis, unit tangent)."""
    B = bind()
    out = [None] * COUNT
    axis, tan = branch(pose.x)
    base = frame(tan, (0, 0, 1)) @ rot((0, 0, 1), np.radians(pose.pitch)) @ rot((1, 0, 0), np.radians(pose.roll))
    bottom = -0.085                                          # the branch axis under the bind pose's belly
    centre = np.array([0.0, 0.62, 0.0])
    place = lambda p: base @ (np.asarray(p, float) - centre) + axis + np.array([0, centre[1] - bottom + pose.y - 0.10, pose.z])
    # the trunk bends about its middle
    joints = JOINTS
    yaw = np.radians(pose.bend) * np.linspace(-0.5, 0.5, N_SPINE)
    mid = N_SPINE // 2
    pts = [None] * (N_SPINE + 1)
    pts[mid] = joints[mid]
    Rs = [rot((0, 1, 0), y) for y in yaw]
    for i in range(mid, N_SPINE):
        pts[i + 1] = pts[i] + Rs[i] @ (joints[i + 1] - joints[i])
    for i in range(mid - 1, -1, -1):
        pts[i] = pts[i + 1] - Rs[i] @ (joints[i + 1] - joints[i])
    swell = np.array([0.1, 0.6, 1.0, 1.0, 0.7, 0.15]) * 0.045 * pose.breath
    hy, hp, hr = np.radians(pose.head) * (-1, 1, 1)
    neck = rot((0, 1, 0), 0.38 * hy) @ rot((0, 0, 1), 0.38 * hp)
    for i in range(N_SPINE):
        R = base @ Rs[i]
        o = place(pts[i])
        if i == N_SPINE - 1:
            R = R @ neck
            o_head = o + R @ (joints[i + 1] - joints[i])
        out[i] = (R @ B[i][0], o, (1.0, 1.0 + 0.25 * swell[i], 1.0 + swell[i]))
    Rh = base @ Rs[-1] @ neck @ rot((0, 1, 0), 0.62 * hy) @ rot((0, 0, 1), 0.62 * hp) @ rot((1, 0, 0), hr)
    out[HEAD] = (Rh, o_head, (1.0, 1.0, 1.0))

    # ---- tail: hangs from the hips, then winds up under itself like a watch spring
    R = base @ Rs[0]
    p = place(pts[0])
    seg = np.abs(np.diff(A.TAIL_X))
    s = (np.cumsum(seg) - 0.5 * seg) / seg.sum()
    droop = np.radians(pose.tail_droop) * smooth(0.0, 0.30, s)
    wind = pose.tail_curl * WIND + np.radians(16) * smooth(0.15, 0.5, s)
    side = np.radians(pose.tail_side) * smooth(0.0, 0.16, s) * smooth(0.62, 0.30, s) + np.radians(pose.tail_sway) * smooth(0.05, 0.9, s)
    drift = 0.0
    for i in range(N_TAIL):
        a = droop[i] + wind[i]
        d = np.array([-np.cos(a) * np.cos(side[i]), -np.sin(a), np.sin(side[i]) + 0.03 * smooth(0.45, 1.0, s[i])])
        z = np.array([-np.sin(side[i]) * np.cos(a), 0, -np.cos(side[i])])
        d = R @ unit(d)
        out[TAIL0 + i] = (frame(d, R @ z), p.copy(), (1.0, 1.0, 1.0))
        p = p + d * seg[i]

    # ---- legs: the feet hold the branch, the rest follows
    for li, name in enumerate(LEG_NAMES):
        j, f = leg(name), pose.feet[name]
        i = 0 if name.startswith("hind") else N_SPINE - 2
        root = out[i][1] + (out[i][0] @ B[i][0].T) @ (j["root"] - B[i][1])
        c, t = branch(f.x)
        F = frame(t, (0, 0, 1)) @ rot((1, 0, 0), np.radians(f.roll) * j["side"])
        ankle_axes = F
        F = F @ rot((0, 1, 0), np.radians(f.turn) * j["side"])
        ankle = c + ankle_axes @ np.array([0, A.GRIP_DROP + f.lift, 0])
        l1, l2 = np.linalg.norm(j["mid"] - j["root"]), np.linalg.norm(j["end"] - j["mid"])
        knee, ankle = two_bone(root, ankle, l1, l2, base @ np.array(POLE[name]))
        o = [k * f.open for k in OPEN]
        for k, (R_, o_) in enumerate(leg_frames(root, knee, ankle, F, j["side"], o)):
            out[LEG0 + 7 * li + k] = (R_, o_, (1.0, 1.0, 1.0))
    return out


def gaze_matrix(side, forward, up):
    """Rotation of an eye turret in head axes: straight out to the side at 0, 0."""
    f, u = np.radians(forward), np.radians(up)
    d = np.array([np.sin(f) * np.cos(u), np.sin(u), side * np.cos(f) * np.cos(u)])
    x = unit(cross((0, 1, 0), d))
    return np.column_stack([x, cross(d, x), d])


# --------------------------------------------------------------------------- #
# Walking: diagonal feet travel together, the hind one a little behind, so there is always something under way
# --------------------------------------------------------------------------- #
STRIDE = 0.64
SWING = 0.30                      # the part of the cycle a foot is off the branch
# where in the cycle each foot lands is 1 - PHASE. Left and right are half a cycle apart, and at every half cycle all
# four feet are down: the walk can stop there.
PHASE = {"front+": 0.64, "hind-": 0.52, "front-": 0.14, "hind+": 0.02}
# where each pair lands, from the trunk. The same for left and right: PHASE already sets them half a stride apart along
# the branch, and any offset between the sides here would push one foothold onto the other.
REST_X = {"front": 1.06, "hind": -0.74}
# the swing: how far off the branch, how many degrees further out to the side, how wide the outer and the inner toes open
LIFT, AROUND, OPEN = 0.22, 60.0, (0.9, 0.5)
STAND = 0.225                     # the trunk's height over the bind pose: high enough for a foot to pass under the belly


def glide(a, b, x):
    """0 to 1 between a and b, starting and stopping with neither speed nor acceleration."""
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def chance(name, k, what):
    """-1..1, its own for every step of every foot: no two steps are quite the same."""
    h = np.random.default_rng((LEG_NAMES.index(name), int(k) + 1000, what))
    return float(h.uniform(-1, 1))


_chance = lru_cache(maxsize=4096)(chance)


def feet_at(cycle):
    """Where the feet are after this many cycles of the walk."""
    out = {}
    for n in LEG_NAMES:
        c = cycle + PHASE[n]
        k = int(np.floor(c + 1e-9))
        f = max(c - k, 0.0)
        hold = lambda i: REST_X[n[:-1]] + STRIDE * (i - PHASE[n]) + 0.022 * _chance(n, i, 0)
        sw = SWING * (1 + 0.10 * _chance(n, k, 1))
        g = min(max((f - 1 + sw) / sw, 0.0), 1.0)
        # the toes let go, the foot peels off and swings wide, hangs a moment over its next hold, settles, and grips
        reach = 0.82 * glide(0.14, 0.80, g) + 0.18 * glide(0.10, 0.94, g)
        up = glide(0.06, 0.46, g) * (1 - glide(0.56, 0.95, g))
        toes = glide(0.0, 0.34, g) * (1 - glide(0.66, 1.0, g))
        high = 1 + 0.10 * _chance(n, k, 2)
        out[n] = Foot(x=hold(k) + (hold(k + 1) - hold(k)) * reach, roll=(44 if n.startswith("front") else 48) + AROUND * up,
                      lift=LIFT * up * high, open=toes, turn=13.0 * (glide(0.05, 0.40, g) * (1 - glide(0.40, 0.75, g)) - 0.8 * glide(0.45, 0.75, g) * (1 - glide(0.75, 1.0, g))))
    return out
