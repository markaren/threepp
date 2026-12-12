"""Do the feet ever touch each other, the belly or the inside of the branch? Walks one whole cycle and measures.

    python check_feet.py
"""
from __future__ import annotations

import numpy as np

import anatomy as A
import rig
from life import Life


def branch(x):                                   # the same curve as stage.branch, without loading the stage
    y, z = 0.055 * np.sin(0.55 * x + 0.6) + 0.045 * x, 0.10 * np.sin(0.37 * x - 0.4)
    d = np.array([1.0, 0.055 * 0.55 * np.cos(0.55 * x + 0.6) + 0.045, 0.10 * 0.37 * np.cos(0.37 * x - 0.4)])
    return np.array([x, y, z]), d / np.linalg.norm(d)


SKIN = 0.007                                     # the scales stand about this far off the smooth form


def balls(leg):
    """Points with radii filling a left foot and the shin above it, in the bind pose, and the bone each rides on."""
    L = A.LEGS[leg]
    end, mid = np.array(L["end"]), np.array(L["mid"])
    P, R, B = [], [], []
    for t in np.linspace(0.35, 1, 10):
        P.append(mid + (end - mid) * t), R.append(L["r"][1] + (L["r"][2] - L["r"][1]) * t), B.append(1)
    c = end - (0, A.GRIP_DROP, 0)
    for dx in (-0.045, 0, 0.045):
        P.append(c + (L["heel"] + dx, A.BRANCH_R + 0.042, 0)), R.append(0.058), B.append(2)
    toes = A.toe_arcs(leg)
    for (b, p, r), (cp, cr) in zip(toes, claws_of(leg)):
        for q, rr in ((p, r), (cp, cr)):
            for i in range(len(q) - 1):
                for t in np.linspace(0, 1, 5):
                    x = q[i] + (q[i + 1] - q[i]) * t
                    a = np.arctan2(x[1] - c[1], abs(x[2] - c[2]))
                    bone = 2 if a > rig.TOE_HINGE[0] else (3 if a > rig.TOE_HINGE[1] else 4)
                    P.append(x), R.append(rr[i] + (rr[i + 1] - rr[i]) * t), B.append(bone if bone == 2 or b > 0 else bone + 2)
    return np.array(P), np.array(R) + SKIN, np.array(B)


def claws_of(leg):
    n = {k: len(A.toe_arcs(k)) for k in A.LEGS}
    c = A.claws()
    return c[:n["front"]] if leg == "front" else c[n["front"]:]


def placed(frames, name, data):
    P, R, B = data
    side = 1.0 if name[-1] == "+" else -1.0
    li, bind = rig.LEG_NAMES.index(name), rig.bind()
    out = np.empty_like(P)
    for b in np.unique(B):
        k = rig.LEG0 + 7 * li + b
        R0, o0 = bind[k]
        R1, o1, _ = frames[k]
        m = B == b
        out[m] = o1 + (P[m] * (1, 1, side) - o0) @ R0 @ R1.T
    return out


CYCLES = 4


def survey(n=560, going=1.0, log=True):
    data = {k: balls(k) for k in A.LEGS}
    life, worst = Life(), {}
    for i in range(n):
        cycle = CYCLES * i / n                   # several: no two steps are quite alike
        for t in (0.0, 0.4):                     # two moments of the body's rocking
            f = rig.solve(life.pose(t + 3.3 * cycle, cycle, going), branch)
            feet = {name: placed(f, name, data[name[:-1]]) for name in rig.LEG_NAMES}
            for leg in A.LEGS:
                r = data[leg][1]
                d = np.linalg.norm(feet[leg + "+"][:, None] - feet[leg + "-"][None], axis=2) - r[:, None] - r[None]
                if d.min() < worst.get(leg + " feet", (9,))[0]:
                    worst[leg + " feet"] = (d.min(), cycle)
            held = rig.feet_at(cycle)
            for name in rig.LEG_NAMES:
                p = feet[name]
                r = data[name[:-1]][1]
                c = np.array([branch(x)[0] for x in p[:, 0]])
                into = np.linalg.norm((p - c)[:, 1:], axis=1) - r - (A.BRANCH_R - 0.012)
                key = "toes in branch, " + ("planted" if held[name].lift == 0 else "swinging")
                if into.min() < worst.get(key, (9,))[0]:
                    worst[key] = (into.min(), cycle)
                # the belly: trunk cross-sections carried by their bone
                R1, o1, _ = f[rig.N_SPINE // 2]
                R0, o0 = rig.bind()[rig.N_SPINE // 2]
                q = o0 + (p - o1) @ R1 @ R0.T
                cy, hh, hw = A.profile(q[:, 0])
                k = np.hypot((q[:, 1] - cy) / hh, q[:, 2] / hw)
                gap = (k - 1) * np.minimum(hh, hw) - r
                use = data[name[:-1]][2] >= 2
                if gap[use].min() < worst.get(name[:-1] + " foot to belly", (9,))[0]:
                    worst[name[:-1] + " foot to belly"] = (gap[use].min(), cycle)
    if log:
        for k, (d, c) in worst.items():
            grip = k.startswith("toes") and d > -0.015                # the pads press into the bark a little
            print(f"{k:28s} {d:+.3f} at cycle {c:.2f}" + ("   holding on" if grip and d < 0 else "   TOUCHING" if d < 0 else ""))
    return worst


if __name__ == "__main__":
    f = rig.feet_at(0.0)
    print("footholds at rest:", {k: round(v.x, 2) for k, v in f.items()})
    survey()
