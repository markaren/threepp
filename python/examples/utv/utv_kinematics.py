"""utv_kinematics -- where every moving part of the TP-UTV is, for any suspension travel and steer.

Pure numpy, no threepp and no bpy: the Blender builder (build_utv_blender.py) imports it to author
the nodes at rest and to pose them for its interference checks, and the threepp rig
(python/examples/rigs/utv_rig.py) imports it to pose the .glb from PhysX every frame. One module,
so the drawn arms reach the drawn knuckles in both.

FRAME
-----
utv_spec.json's: +Y up, +Z ahead, +X to the car's LEFT, metres, origin on the ground under the
middle of the wheelbase at static ride. Every transform here is in that frame with the BODY
held still (the body is the root): a node's (position, quaternion xyzw, scale) as a direct child
of the .glb's root node `utv`.

NODES (all direct children of `utv`; c in FL FR RL RR)
------------------------------------------------------
    body                     everything sprung and rigid: frame, cage, roof, panels, seats, dash,
                             lamps, bumpers, engine, front diff, rear transaxle, the rack
    steering_wheel           origin at the wheel's centre, turns about spec steering.column_axis
    wheel_c                  tyre + rim + disc, origin at the hub centre, spins about local +X
    knuckle_c   (front)      upright + caliper + steering arm, origin at the hub centre
    carrier_c   (rear)       hub carrier + caliper, origin at the hub centre
    arm_lower_c, arm_upper_c (front) A-arms, origin at their hinge's midpoint, turn about the hinge
    trailing_arm_c (rear)    origin at its pivot, turns about spec rear.trailing_axis
    rod_upper_c, rod_lower_c (rear)  radius rods              } LINKS: origin at the inner end,
    tie_rod_c   (front)      inner end at the rack            } local +Y along the link toward
    axle_c                   inner end at the diff            } the outer end; drawn stretched
    spring_c                 inner end at the lower seat      } along local +Y (scale.y)
    shock_body_c             origin at the top eye, local +Y toward the bottom eye (never stretched)
    shock_shaft_c            origin at the bottom eye, local +Y toward the top eye (never stretched)

Every node but the links and the shock parts is authored with an IDENTITY rotation at rest: its
geometry is the spec frame's, less the node's origin. A link's (and a shock part's) rest rotation
is link_quat(p0, p1): local +Y along p0 -> p1, local +Z the spec's +X made square to it (roll is
fixed so a flat or bolted link still reads right when posed). static_nodes() gives all of them.

POSE
----
pose(dy, steer, spin) takes, per corner in PhysX's order (FL, FR, RL, RR):
    dy     the hub's rise over static ride along the body's +Y (m): PhysX's jounce - static_jounce
    steer  the road wheel's steer angle (rad, + toward +X, the car's left); 0 at the rear
    spin   the wheel's roll angle about its axle (rad, + rolls the car forward)
and returns {name: (position(3), quaternion xyzw(4), scale(3))} for every node above.

The front hub rides on its lower arm's arc and the rear hub on its trailing arm's arc, so the
drawn hub moves a few centimetres sideways (front) or fore-aft (rear) of PhysX's straight-down
travel, and a front knuckle steers about its kingpin (through the ball joints, inboard of the hub),
so at lock its hub swings a few centimetres round. PhysX's contact stays where PhysX puts it; the
drawing keeps its arms rigid.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

CORNERS = ("FL", "FR", "RL", "RR")          # PhysX's wheel order
SPEC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utv_spec.json")


def load_spec(path=None):
    with open(path or SPEC_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def qaxis(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(0.5 * angle)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(0.5 * angle)])


def qrot(q, v):
    """v rotated by q."""
    x, y, z, w = map(float, q)                      # plain floats: np.cross on one vector costs ten times this
    a, b, c = map(float, v)
    tx, ty, tz = y * c - z * b + w * a, z * a - x * c + w * b, x * b - y * a + w * c
    return np.array([a + 2.0 * (y * tz - z * ty), b + 2.0 * (z * tx - x * tz), c + 2.0 * (x * ty - y * tx)])


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qfrom_mat(m):
    """Unit quaternion (x, y, z, w) of a rotation matrix."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0.0:
        s = 0.5 / math.sqrt(t + 1.0)
        q = [(m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s, 0.25 / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def link_quat(p0, p1):
    """A link's rest rotation: local +Y along p0 -> p1, local +Z the frame's +X (the car's left)
    made square to it (or +Z ahead, for a link that runs across the car)."""
    y = np.asarray(p1, float) - np.asarray(p0, float)
    y /= np.linalg.norm(y)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(float(y @ ref)) > 0.9:
        ref = np.array([0.0, 0.0, 1.0])
    z = ref - (ref @ y) * y
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    return qfrom_mat(np.column_stack([x, y, z]))


def qbetween(a, b):
    """The shortest rotation taking direction a to direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    c = np.cross(a, b)
    d = float(a @ b)
    if d < -0.999999:
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        return qaxis(perp, math.pi)
    q = np.array([c[0], c[1], c[2], 1.0 + d])
    return q / np.linalg.norm(q)


def rotate_about(p, origin, axis, angle):
    o = np.asarray(origin, float)
    return o + qrot(qaxis(axis, angle), np.asarray(p, float) - o)


def solve_swing(p, origin, axis, target_y):
    """The angle (rad) about `axis` through `origin` that takes point p to height target_y, the
    root nearest 0; the reachable extreme when target_y is out of reach."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    u = np.asarray(p, float) - np.asarray(origin, float)
    par = a * (a @ u)
    perp = u - par
    w = np.cross(a, perp)
    # y(theta) = origin.y + par.y + perp.y cos + w.y sin
    A, B = perp[1], w[1]
    C = origin[1] + par[1]
    R = math.hypot(A, B)
    if R < 1e-9:
        return 0.0
    alpha = math.atan2(B, A)
    c = (target_y - C) / R
    c = max(-1.0, min(1.0, c))
    d = math.acos(c)
    cands = [alpha + d, alpha - d]
    cands = [((t + math.pi) % (2 * math.pi)) - math.pi for t in cands]
    return min(cands, key=abs)


# ---------------------------------------------------------------- the car
class UtvKinematics:
    """The spec's hardpoints per corner and the pose of every moving node (module docstring)."""

    def __init__(self, spec=None):
        self.spec = spec = spec if spec is not None else load_spec()
        s = spec["suspension"]
        w = spec["wheels"]
        st = spec["steering"]
        self.static_jounce = float(s["static_jounce"])
        self.travel = float(s["travel"])
        self.co = s["coilover"]
        self.steer_centre = np.array(st["wheel_centre"], float)
        self.column_axis = np.array(st["column_axis"], float)
        self.steer_ratio = float(st["ratio"])
        self.corner = {}
        for c in CORNERS:
            m = np.array([1.0, 1.0, 1.0]) if c[1] == "L" else np.array([-1.0, 1.0, 1.0])
            front = c[0] == "F"
            src = s["front"] if front else s["rear"]
            P = lambda v: np.asarray(v, float) * m                       # noqa: E731 - mirror a left point
            d = {"front": front, "hub": P(w["hub"] if front else w["hub_rear"])}
            if front:
                lh = [P(v) for v in src["lower_hinge"]]
                uh = [P(v) for v in src["upper_hinge"]]
                d.update(lower_bj=P(src["lower_bj"]), upper_bj=P(src["upper_bj"]),
                         lower_mid=0.5 * (lh[0] + lh[1]), lower_axis=_unit(lh[0] - lh[1]),
                         upper_mid=0.5 * (uh[0] + uh[1]), upper_axis=_unit(uh[0] - uh[1]),
                         tie=[P(v) for v in src["tie_rod"]])
            else:
                d.update(pivot=P(src["trailing_pivot"]), t_axis=_unit(np.asarray(src["trailing_axis"], float) * m),
                         t_end=P(src["trailing_end"]),
                         rod_upper=[P(v) for v in src["rod_upper"]], rod_lower=[P(v) for v in src["rod_lower"]])
            d.update(shock_top=P(src["shock_top"]), shock_bottom=P(src["shock_bottom"]),
                     axle=[P(v) for v in src["axle"]])
            self.corner[c] = d
        self.rest = self._rest()

    # -- rest -----------------------------------------------------------------------------
    def _links(self, c, d):
        """The corner's links at rest: name -> (p0, p1)."""
        out = {f"axle_{c}": tuple(d["axle"])}
        if d["front"]:
            out[f"tie_rod_{c}"] = tuple(d["tie"])
        else:
            out[f"rod_upper_{c}"] = tuple(d["rod_upper"])
            out[f"rod_lower_{c}"] = tuple(d["rod_lower"])
        return out

    def spring_seats(self, top, bottom):
        """The spring's lower and upper seat on a shock from `top` to `bottom`."""
        u = _unit(top - bottom)
        return bottom + float(self.co["spring_seat_from_bottom"]) * u, top - float(self.co["spring_seat_from_top"]) * u

    def _rest(self):
        I = np.array([0.0, 0.0, 0.0, 1.0])
        one = np.ones(3)
        n = {"body": (np.zeros(3), I, one), "steering_wheel": (self.steer_centre.copy(), I, one)}
        for c, d in self.corner.items():
            n[f"wheel_{c}"] = (d["hub"].copy(), I, one)
            if d["front"]:
                n[f"knuckle_{c}"] = (d["hub"].copy(), I, one)
                n[f"arm_lower_{c}"] = (d["lower_mid"].copy(), I, one)
                n[f"arm_upper_{c}"] = (d["upper_mid"].copy(), I, one)
            else:
                n[f"carrier_{c}"] = (d["hub"].copy(), I, one)
                n[f"trailing_arm_{c}"] = (d["pivot"].copy(), I, one)
            for name, (p0, p1) in self._links(c, d).items():
                n[name] = (p0.copy(), link_quat(p0, p1), one)
            top, bot = d["shock_top"], d["shock_bottom"]
            n[f"shock_body_{c}"] = (top.copy(), link_quat(top, bot), one)
            n[f"shock_shaft_{c}"] = (bot.copy(), link_quat(bot, top), one)
            s0, s1 = self.spring_seats(top, bot)
            n[f"spring_{c}"] = (s0, link_quat(s0, s1), one)
        return n

    def static_nodes(self):
        """{name: (position, quaternion xyzw, scale)} at rest: the .glb's authored transforms."""
        return {k: (p.copy(), q.copy(), s.copy()) for k, (p, q, s) in self.rest.items()}

    def link_length(self, name):
        """A link's (or the spring's) length at rest."""
        if name.startswith("spring_"):
            d = self.corner[name.split("_")[-1]]
            s0, s1 = self.spring_seats(d["shock_top"], d["shock_bottom"])
            return float(np.linalg.norm(s1 - s0))
        c = name.split("_")[-1]
        p0, p1 = self._links(c, self.corner[c])[name]
        return float(np.linalg.norm(p1 - p0))

    # -- posed ----------------------------------------------------------------------------
    def _link(self, name, p0, p1, stretch=True):
        """A link from p0 to p1: its rest rotation turned onto the new direction, scale.y the stretch."""
        _, q0, _ = self.rest[name]
        rest_dir = qrot(q0, [0.0, 1.0, 0.0])
        d = np.asarray(p1, float) - np.asarray(p0, float)
        q = qmul(qbetween(rest_dir, d), q0)
        sc = np.ones(3)
        if stretch:
            sc[1] = float(np.linalg.norm(d)) / max(self.link_length(name), 1e-9)
        return (np.asarray(p0, float).copy(), q, sc)

    def pose(self, dy, steer, spin):
        """{name: (position, quaternion xyzw, scale)} for every node, body held still (module doc)."""
        I = np.array([0.0, 0.0, 0.0, 1.0])
        one = np.ones(3)
        out = {"body": (np.zeros(3), I, one)}
        steer_front = 0.5 * (float(steer[0]) + float(steer[1]))
        out["steering_wheel"] = (self.steer_centre.copy(),
                                 qaxis(self.column_axis, -self.steer_ratio * steer_front), one)
        X = np.array([1.0, 0.0, 0.0])
        for i, c in enumerate(CORNERS):
            d = self.corner[c]
            rise = float(np.clip(dy[i], -self.static_jounce, self.travel - self.static_jounce))
            q_spin = qaxis(X, float(spin[i]))
            if d["front"]:
                th_l = solve_swing(d["lower_bj"], d["lower_mid"], d["lower_axis"], d["lower_bj"][1] + rise)
                bj = rotate_about(d["lower_bj"], d["lower_mid"], d["lower_axis"], th_l)
                delta = bj - d["lower_bj"]
                hub = d["hub"] + delta
                ubj = d["upper_bj"] + delta
                th_u = solve_swing(d["upper_bj"], d["upper_mid"], d["upper_axis"], ubj[1])
                # the knuckle steers about its kingpin, the line through the two ball joints (inboard of
                # the hub: the hub swings round it as a real one does, and the tyre clears the arms)
                king = _unit(ubj - bj)
                q_steer = qaxis(king, float(steer[i]))
                on_knuckle = lambda p: bj + qrot(q_steer, np.asarray(p, float) + delta - bj)   # noqa: E731
                hub = on_knuckle(d["hub"])
                out[f"arm_lower_{c}"] = (d["lower_mid"].copy(), qaxis(d["lower_axis"], th_l), one)
                out[f"arm_upper_{c}"] = (d["upper_mid"].copy(), qaxis(d["upper_axis"], th_u), one)
                out[f"knuckle_{c}"] = (hub, q_steer, one)
                out[f"wheel_{c}"] = (hub.copy(), qmul(q_steer, q_spin), one)
                out[f"tie_rod_{c}"] = self._link(f"tie_rod_{c}", d["tie"][0], on_knuckle(d["tie"][1]))
                out[f"axle_{c}"] = self._link(f"axle_{c}", d["axle"][0], on_knuckle(d["axle"][1]))
                bot = rotate_about(d["shock_bottom"], d["lower_mid"], d["lower_axis"], th_l)
            else:
                phi = solve_swing(d["t_end"], d["pivot"], d["t_axis"], d["t_end"][1] + rise)
                q_arm = qaxis(d["t_axis"], phi)
                hub = rotate_about(d["hub"], d["pivot"], d["t_axis"], phi)
                out[f"trailing_arm_{c}"] = (d["pivot"].copy(), q_arm, one)
                out[f"carrier_{c}"] = (hub, q_arm, one)
                out[f"wheel_{c}"] = (hub.copy(), q_spin, one)
                on_arm = lambda p: rotate_about(p, d["pivot"], d["t_axis"], phi)            # noqa: E731
                out[f"rod_upper_{c}"] = self._link(f"rod_upper_{c}", d["rod_upper"][0], on_arm(d["rod_upper"][1]))
                out[f"rod_lower_{c}"] = self._link(f"rod_lower_{c}", d["rod_lower"][0], on_arm(d["rod_lower"][1]))
                out[f"axle_{c}"] = self._link(f"axle_{c}", d["axle"][0], on_arm(d["axle"][1]))
                bot = on_arm(d["shock_bottom"])
            top = d["shock_top"]
            out[f"shock_body_{c}"] = self._link(f"shock_body_{c}", top, bot, stretch=False)
            out[f"shock_shaft_{c}"] = self._link(f"shock_shaft_{c}", bot, top, stretch=False)
            s0, s1 = self.spring_seats(top, bot)
            out[f"spring_{c}"] = self._link(f"spring_{c}", s0, s1)
        return out

    def shock_length(self, c, rise):
        """The coil-over's eye-to-eye length at a hub rise (m): for the builder's stroke check."""
        dy = [0.0] * 4
        dy[CORNERS.index(c)] = rise
        p = self.pose(dy, [0.0] * 4, [0.0] * 4)
        top = self.corner[c]["shock_top"]
        q = p[f"shock_shaft_{c}"][0]
        return float(np.linalg.norm(top - q))


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    k = UtvKinematics()
    for c in ("FL", "RL"):
        lo, hi = -k.static_jounce, k.travel - k.static_jounce
        print(c, "shock eye-to-eye droop/static/bump: %.3f %.3f %.3f"
              % (k.shock_length(c, lo), k.shock_length(c, 0.0), k.shock_length(c, hi)))
    p = k.pose([0.3, -0.16, 0.3, -0.16], [0.6, 0.6, 0, 0], [0.0] * 4)
    for c in CORNERS:
        print(c, "hub at full bump/droop", np.round(p[f"wheel_{c}"][0], 3), "spring scale %.2f" % p[f"spring_{c}"][2][1])
