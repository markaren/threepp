"""The take-off: crouch, unfold, leap and climb away. Takeoff.pose(t) poses the rig."""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

import flight as FL
from geo import norm, smoothstep
from rig import J, NJ, from_trunk, slerp, to_local

# ------------------------------------------------------------------ the take-off
LENGTH = 5.2  # s
UNFOLD = 1.70  # the first downstroke starts
LEAP = 1.80  # the feet leave the rock
LEGS = ((J["l_thigh"], J["l_foot"]), (J["r_thigh"], J["r_foot"]))

# half open, raised above the back: the way from folded to the top of a stroke
MID = dict(shoulder=(0.0, 24.0, 55.0), elbow=(0.0, -34.0, 0.0), wrist=(0.0, 66.0, -6.0), fingers=(0.0, 10.0, 0.0),
           lift=0.0, pitch=0.0, tail=0.0)

# time, nose-up angle of the trunk (None = as perched), rise, run (m)
TRUNK = [(0.00, None, 0.000, 0.00), (0.85, None, 0.000, 0.00), (1.28, 27, -0.055, 0.03), (1.52, 30, -0.062, 0.045),
         (1.80, 36, 0.080, 0.19), (2.10, 29, 0.150, 0.46), (2.50, 17, 0.130, 0.90), (3.00, 8, 0.200, 1.65),
         (3.70, 2, 0.430, 2.90), (4.50, 0, 0.740, 4.50), (5.20, 0, 1.050, 6.00)]


def ease(a, b, t):
    return float(smoothstep(a, b, t))


def path(times, values, soft=0.075):
    """A curve through the key poses with the corners taken off: `soft` seconds of rounding, speed kept at the ends."""
    f = PchipInterpolator(times, values)
    t0, t1, dt = times[0], times[-1], 1 / 240
    t = np.arange(t0 - 0.6, t1 + 0.6, dt)
    v = f(np.clip(t, t0, t1)) + np.minimum(t - t0, 0) * f(t0, 1) + np.maximum(t - t1, 0) * f(t1, 1)
    return CubicSpline(t, gaussian_filter1d(v, soft / dt, mode="nearest"))


class Takeoff:
    def __init__(self, Rf, Tf):
        self.Rf, self.Tf = Rf, Tf
        self.fold_R, self.fold_T = to_local(Rf, Tf)
        v = Rotation.from_matrix(Rf[0]).as_rotvec()
        self.tip = -math.degrees(v[0])  # nose up, as perched
        t = [k[0] for k in TRUNK]
        self.angle = path(t, [self.tip if k[1] is None else k[1] for k in TRUNK])
        self.rise = path(t, [k[2] for k in TRUNK])
        self.run = path(t, [k[3] for k in TRUNK])
        # the wingbeat's phase: slower, deeper strokes while climbing out
        self.ts = np.linspace(UNFOLD, LENGTH + 0.5, 600)
        period = 0.70 - 0.08 * smoothstep(2.6, 3.8, self.ts) + 0.025 * np.sin(2.9 * self.ts + 0.4)   # no metronome
        begin = smoothstep(UNFOLD - 0.02, UNFOLD + 0.20, self.ts)     # out of the raised wing the first stroke gathers speed
        self.phases = np.r_[0.0, np.cumsum(np.diff(self.ts) * (begin / period)[:-1])]

    def amplitude(self, t):
        return 1.0 + 0.26 * (1 - ease(2.7, 3.9, t)) + 0.05 * math.sin(3.7 * t + 1.0) * ease(1.9, 2.6, t)

    def stroke(self, t):
        pose = FL.beat(float(np.interp(t, self.ts, self.phases)))
        A = self.amplitude(t)
        sh = pose["shoulder"]
        pose["shoulder"] = (sh[0], sh[1], 6 + (sh[2] - 6) * A)
        return pose

    def root(self, t):
        """Rotation and position of the trunk."""
        R = slerp(self.Rf[0], FL.rot(0, -float(self.angle(t))), ease(0.85, 1.22, t))
        pos = self.Tf[0] + np.array((0.0, float(self.rise(t)), float(self.run(t))))
        return R, pos

    def planted(self, foot, R_root, p_root):
        """The foot's joint relative to a trunk there, while its toes stay on the rock."""
        local_R = R_root.T @ self.Rf[foot]
        local_T = R_root.T @ (self.Tf[foot] - p_root) - (FL.BIND[foot] - FL.BIND[0])
        return local_R, local_T

    def thigh(self, R, T, R_root, p_root, thigh, foot, tuck):
        """The thigh rides with the hip and swings to keep pointing at the ankle."""
        hip = p_root + R_root @ (FL.BIND[thigh] - FL.BIND[0])
        hip0 = self.Tf[0] + self.Rf[0] @ (FL.BIND[thigh] - FL.BIND[0])
        ankle = p_root + R_root @ (FL.BIND[foot] - FL.BIND[0] + T[foot])
        a0, a1 = norm(self.Tf[foot] - hip0), norm(ankle - hip)
        axis = np.cross(a0, a1)
        s = np.linalg.norm(axis)
        swing = np.eye(3) if s < 1e-6 else Rotation.from_rotvec(axis / s * math.atan2(s, a0 @ a1)).as_matrix()
        reach = np.linalg.norm(ankle - hip) - np.linalg.norm(self.Tf[foot] - hip0)
        world_p = self.Tf[thigh] + (hip - hip0) + a1 * reach * 0.55
        R[thigh] = slerp(R_root.T @ swing @ self.Rf[thigh], np.eye(3), tuck)
        T[thigh] = (R_root.T @ (world_p - p_root) - (FL.BIND[thigh] - FL.BIND[0])) * (1 - tuck)

    def pose(self, t, look=None):
        """-> joint rotations and translations, and the shape weight of every region.

        look: head turn toward the bird's left as a share of 17 degrees, in place of the scripted glance."""
        t = float(t)
        fold_R, fold_T = self.fold_R, self.fold_T
        flap = ease(UNFOLD, UNFOLD + 0.25, t)
        beat = self.stroke(max(t, UNFOLD))
        R_root, p_root = self.root(t)
        R_root = R_root @ FL.rot(0, beat["pitch"] * flap)
        p_root = p_root + np.array((0.0, beat["lift"] * flap * self.amplitude(t), 0.0))

        R = [np.eye(3) for _ in range(NJ)]
        T = np.zeros((NJ, 3))
        R[0], T[0] = R_root, p_root - FL.BIND[0]

        # head: a look toward us, then level and ahead while the body works under it
        if look is None:
            look = ease(0.08, 0.35, t) * (1 - ease(0.62, 0.92, t))
        facing = FL.rot(1, 17.0 * look) @ self.Rf[J["head"]]
        level = ease(0.95, 1.95, t)
        R[J["head"]] = R_root.T @ slerp(facing, np.eye(3), level)
        T[J["head"]] = fold_T[J["head"]] * (1 - level)

        # tail: fans as the wings open, presses down in the leap
        fan = ease(1.15, 1.70, t)
        press = ease(1.45, 1.80, t) * (1 - ease(2.15, 2.70, t))
        R[J["tail"]] = slerp(fold_R[J["tail"]], FL.rot(0, beat["tail"] * flap - 16 * press), fan)
        T[J["tail"]] = fold_T[J["tail"]] * (1 - fan)

        # wings: folded -> raised half open -> top of the first stroke -> beating
        top_R, _ = FL.local_pose(self.stroke(UNFOLD))
        mid_R, _ = FL.local_pose(MID)
        now_R, _ = FL.local_pose(beat)
        w2 = ease(1.30, UNFOLD, t)
        # the arm lifts first, the hand flicks out after it
        opening = [ease(*span, t) for span in ((0.95, 1.32), (1.00, 1.36), (1.10, 1.45), (1.10, 1.45))]
        q_fold, q_mid, q_top = from_trunk(fold_R), from_trunk(mid_R), from_trunk(top_R)
        q = {}
        for j in q_fold:
            k = (j - J["l_shoulder"]) % 4 if j < J["r_shoulder"] else j - J["r_shoulder"]
            q[j] = slerp(slerp(q_fold[j], q_mid[j], opening[k]), q_top[j], w2)
        for j in q:
            p = FL.PARENT[j]
            R[j] = (q[j] if p == 0 else q[p].T @ q[j]) if t < UNFOLD else now_R[j]
            T[j] = fold_T[j] * (1 - opening[0])

        # legs: gripping the rock until the leap, then trailing, then folded under the tail
        tuck = ease(2.10, 2.85, t)
        R_lift, p_lift = self.root(LEAP)
        for thigh, foot in LEGS:
            held_R, held_T = self.planted(foot, R_lift, p_lift)
            off = ease(LEAP - 0.05, LEAP + 0.11, t)                  # peeled off the rock, not switched off it
            if off < 1:
                on_R, on_T = self.planted(foot, R_root, p_root)
                held_R, held_T = slerp(on_R, held_R, off), on_T * (1 - off) + held_T * off
            R[foot], T[foot] = slerp(held_R, np.eye(3), tuck), held_T * (1 - tuck)
            self.thigh(R, T, R_root, p_root, thigh, foot, tuck)

        mu = dict(wing=1 - ease(0.98, 1.24, t), hand=1 - ease(1.14, 1.40, t), body=1 - ease(1.05, 1.90, t),
                  tail=1 - ease(1.20, 1.80, t), legs=1 - ease(2.10, 2.80, t))
        return R, T, mu
