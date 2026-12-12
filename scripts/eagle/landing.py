"""The way back: in from behind the perch, swoop up, brake, grip and fold.

The last pose is the take-off's first. Landing.pose(t) poses the rig.
"""
from __future__ import annotations

import numpy as np
import flight as FL
import takeoff as TO
from rig import J, from_trunk, slerp
from takeoff import LEGS, ease, path

LENGTH = 6.0  # s
BRAKE = 2.15  # the first braking stroke starts, wings up
TOUCH = 3.10  # talons on the rock

# time, nose-up angle of the trunk (None = as perched), height and distance from the perched spot (m)
TRUNK = [(0.00, 0, 0.55, -6.20), (0.70, 0, 0.30, -4.40), (1.40, 2, 0.00, -2.70), (2.00, 10, -0.07, -1.55),
         (2.50, 38, 0.12, -0.72), (2.85, 62, 0.17, -0.22), (3.10, 56, 0.008, -0.005), (3.35, 36, -0.065, 0.025),
         (3.75, 46, -0.005, 0.005), (4.30, None, 0.0, 0.0), (LENGTH, None, 0.0, 0.0)]


def brake(phase):
    """A back-pedalling stroke: with the trunk upright, down in body terms is forward in the world."""
    base = FL.beat(phase)
    a = 2 * np.pi * (phase % 1.0)
    c, down, rise = np.cos(a), FL.half(np.sin(a)), FL.half(-np.sin(a))
    base.update(shoulder=(-19 + 8 * down, 3 - 12 * down + 6 * rise, 16 + 33 * c),
                elbow=(0.0, -6 * rise, 5 * np.cos(a - 0.5)),
                wrist=(0.0, 13 * rise - 5, 5 + 7 * down - 14 * rise),
                fingers=(0.0, 4 * rise, 8 + 8 * down - 7 * rise), lift=0.0, pitch=0.0, tail=0.0)
    return base


class Landing:
    def __init__(self, takeoff):
        self.to = takeoff
        t = [k[0] for k in TRUNK]
        self.angle = path(t, [takeoff.tip if k[1] is None else k[1] for k in TRUNK])
        self.rise = path(t, [k[2] for k in TRUNK], 0.045)      # a landing is allowed some thump
        self.run = path(t, [k[3] for k in TRUNK], 0.045)
        R_touch, p_touch = self.root(TOUCH)
        # held this way relative to the trunk, the feet arrive exactly on the grip
        self.reach = {foot: takeoff.planted(foot, R_touch, p_touch) for _, foot in LEGS}

    def root(self, t):
        R = slerp(FL.rot(0, -float(self.angle(t))), self.to.Rf[0], ease(3.9, 4.5, t))
        return R, self.to.Tf[0] + np.array((0.0, float(self.rise(t)), float(self.run(t))))

    def stroke(self, t):
        cruise = FL.beat((t - BRAKE) / FL.PERIOD)
        glide = ease(0.70, 1.00, t) * (1 - ease(1.35, 1.65, t))
        cruise = FL.mix(cruise, FL.GLIDE, glide)
        if t < 3.15:
            braking = brake((t - BRAKE) / 0.50)
        elif t < 3.66:  # one more stroke to catch its balance, coming to rest with the wings up
            u = (t - 3.15) / 0.51
            braking = brake(1.02 * (u ** 3 - 2 * u ** 2 + u) + 3 * u ** 2 - 2 * u ** 3)
        else:
            braking = brake(0.0)
        return FL.mix(cruise, braking, ease(1.98, 2.28, t))

    def pose(self, t):
        """-> joint rotations and translations, and the shape weight of every region."""
        t, to = float(t), self.to
        fold_R, fold_T = to.fold_R, to.fold_T
        beat = self.stroke(t)
        flying = 1 - ease(1.8, 2.3, t)
        R_root, p_root = self.root(t)
        R_root = R_root @ FL.rot(0, beat["pitch"] * flying)
        p_root = p_root + np.array((0.0, beat["lift"] * flying, 0.0))

        R = [np.eye(3) for _ in range(FL.NJ)]
        T = np.zeros((FL.NJ, 3))
        R[0], T[0] = R_root, p_root - FL.BIND[0]

        # head: level and watching the spot, then as perched, with a look toward us at the end
        watch = FL.rot(0, 14.0 * ease(1.9, 2.5, t) * (1 - ease(3.05, 3.5, t)))
        look = ease(4.65, 4.95, t) * (1 - ease(5.40, 5.80, t))
        perched = FL.rot(1, 17.0 * look) @ to.Rf[J["head"]]
        settle = ease(3.35, 4.30, t)
        R[J["head"]] = R_root.T @ slerp(watch, perched, settle)
        T[J["head"]] = fold_T[J["head"]] * settle

        # tail: spread and pressed down to brake, then closed
        press = ease(1.75, 2.40, t) * (1 - ease(3.30, 3.85, t))
        shut = ease(3.75, 4.35, t)
        R[J["tail"]] = slerp(FL.rot(0, beat["tail"] * flying - 36 * press), fold_R[J["tail"]], shut)
        T[J["tail"]] = fold_T[J["tail"]] * shut

        # wings: flying and braking, then hand first back down through half open to folded
        if t < 3.66:
            now, _ = FL.local_pose(beat)
            for first in (J["l_shoulder"], J["r_shoulder"]):
                for j in range(first, first + 4):
                    R[j] = now[j]
        else:
            top, _ = FL.local_pose(brake(0.0))
            mid, _ = FL.local_pose(TO.MID)
            q_top, q_mid, q_fold = from_trunk(top), from_trunk(mid), from_trunk(fold_R)
            half = [ease(*span, t) for span in ((3.74, 4.18), (3.72, 4.14), (3.66, 4.04), (3.66, 4.04))]
            shut_ = [ease(*span, t) for span in ((4.00, 4.58), (3.94, 4.50), (3.86, 4.38), (3.86, 4.38))]
            shuffle = ease(4.80, 5.02, t) * (1 - ease(5.10, 5.34, t))
            q = {}
            for j in q_top:
                k = j - (J["l_shoulder"] if j < J["r_shoulder"] else J["r_shoulder"])
                q[j] = slerp(slerp(q_top[j], q_mid[j], half[k]), q_fold[j], shut_[k])
                q[j] = slerp(q[j], q_mid[j], 0.07 * shuffle)
            for j in q:
                p = FL.PARENT[j]
                R[j] = q[j] if p == 0 else q[p].T @ q[j]
                k = j - (J["l_shoulder"] if j < J["r_shoulder"] else J["r_shoulder"])
                T[j] = fold_T[j] * shut_[k]

        # legs: swung down and forward, toes open, then they take the weight
        out = ease(2.05, 2.75, t)
        for thigh, foot in LEGS:
            if t < TOUCH:
                held_R, held_T = self.reach[foot]
                R[foot], T[foot] = slerp(np.eye(3), held_R, out), held_T * out
                # the talons reach the rock a moment ahead of the body's weight
                grab = ease(TOUCH - 0.16, TOUCH, t)
                if grab > 0:
                    on_R, on_T = to.planted(foot, R_root, p_root)
                    R[foot], T[foot] = slerp(R[foot], on_R, grab), T[foot] * (1 - grab) + on_T * grab
            else:
                R[foot], T[foot] = to.planted(foot, R_root, p_root)
            to.thigh(R, T, R_root, p_root, thigh, foot, 1 - out)

        mu = dict(wing=ease(4.02, 4.48, t), hand=ease(3.92, 4.38, t), body=ease(3.85, 4.50, t),
                  tail=ease(3.80, 4.40, t), legs=ease(1.95, 2.45, t))
        return R, T, mu
