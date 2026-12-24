"""
usv_rig -- a boat on the FFT ocean: her strips, her drive, her mark on the sea.

Four things, and nothing scene-specific:

  * ``StripHull`` -- one boat on her Bonjean strips: <boat>_spec.json and <boat>_hydro.json
                     (schema threepp.usv_hydro/1, what build_<boat>_blender.py writes). The
                     half-section tables are sampled under each station on both sides against
                     ocean.sample_height, and the strip forces and their moments heave, pitch
                     and roll a 6-DOF rigid body. What moves her over the water is one of two
                     things: a soft DP toward a target pose (the default: she rides the waves
                     and holds station, or follows a route), or a drive (``hull.drive``).
  * the drives    -- ``Waterjet`` (the Mariner), ``AzimuthPods`` (the Otter X) and
                     ``FixedPods`` (the Otter): thrust, hull resistance and the lumped
                     manoeuvring terms, the helm and how fast the actuators follow it, the
                     actuator nodes of the .glb. ``drive_for(hull)`` makes a boat's.
  * ``Footprint`` -- the hull footprint on the ocean, or on one of its vessels
                     (``ocean.vessel(i)``) where several boats share a sea.
  * ``Wash``      -- what her propulsors and her hull leave ON the water: the races of her
                     propellers or her jet, and the lane astern of her hull, as sources of the
                     ocean's wake field (``ocean.wake_field``, a patch of it for each boat).

Nothing here imports threepp or opens a window, and nothing reads a module global belonging to
a scene: a scene hands in its ocean, its loaded .glb and its own wake figures.

FRAMES
------
Vessel frame (the spec's): X forward, Y up, Z starboard, origin on the baseline amidships. The
rigid body tracks the CoG in world space and a rotation R (vessel -> world); positive yaw turns
to port, positive pitch lifts the bow, positive roll puts the starboard side down. A heading a
points the vessel's +X along world (cos a, 0, -sin a).

ORDER IN A FRAME
----------------
ocean.sample_height reads a rendered field (two frames back), so a boat steps AFTER a render::

    hull = StripHull("otter", ocean)
    hull.seat(x, z, heading)
    footprint = Footprint(hull, ocean)
    wash = Wash(hull, drive_for(hull), ocean, 0)      # ocean.wake_field.resolution set before the first render

    # on a DP, along a route                    # under her own power
    drive = drive_for(hull).bind(glb_root)      hull.drive = drive_for(hull).bind(glb_root)
    hull.set_target(x, z, hd, vx, vz, rate)     hull.drive.throttle_cmd = 1.0
    hull.advance(dt, substeps)                  hull.drive.tick(dt); hull.advance(dt, substeps)
    u = footprint.update()                      u = footprint.update()
    drive.follow(u, rate, dt)
    ocean.clear_wake_sources()                  # once a frame, before the boats' washes
    wash.update(dt)
    hull.place(glb_root); drive.pose()          hull.place(glb_root); hull.drive.pose()

PER-BOAT NUMBERS
----------------
The spec's ``strip_model`` block holds what the strip model needs beyond the tables: where each
half's water level is read (``probe_z``) and the ocean's hull footprint, and optionally her
roll damping as a fraction of critical (``roll_zeta``, default 0.15) and her roll added inertia
as a fraction of her own (``roll_added``, default 0.25). A spec without one gets the first two
from its design waterline. The drives read the spec's ``propulsion`` block; their
lumped resistance and damping figures are tuned per boat and stand in the classes below.

MANOEUVRING (opt-in, ``hull.manoeuvring = True``, a hull under her own power with pods)
--------------------------------------------------------------------------------------
Off by default; with it off nothing above changes. On, the horizontal plane (surge, sway, yaw)
follows the 3-DOF manoeuvring model in water-relative velocity (Fossen, Handbook of Marine
Craft Hydrodynamics and Motion Control, 2011, ch. 6 and 10), and heave, roll and pitch stay
on the strips::

    M nu_r' + C(nu_r) nu_r + D(nu_r) nu_r = tau        nu_r = (u_r, v_r, r), body x ahead, y to starboard
    eta' = R(psi) nu_r + V_c                            eta = (north, east, psi), psi clockwise from north

    M = M_RB + M_A = diag(m + a11, m + a22, I_z + a66)  (the origin is the CoG)
    C = C_RB + C_A, both on nu_r (Kirchhoff):  C nu_r = (-(m + a22) v_r r, (m + a11) u_r r, (a22 - a11) u_r v_r)

The third term of C nu_r is the Munk moment. V_c is ``hull.current``, a uniform steady current
(world x east, y up, z south, m/s; its y is not used). The numbers are the rig's own, none of
them identified: a11, a22, a66 are the added-mass fractions StripHull has always used (0.05 m,
0.60 m, 0.30 I_z, "the usual rough figures for a hull this shape"); D(nu_r) nu_r is the
drive's lumped terms taken on water-relative velocity: surge resistance R(u_r) (linear,
quadratic, the wave-making hump), sway KV1 (|u_r| + 1) v_r + KV2 v_r |v_r| acting at the CoG's
station (so no yaw moment from sway: N_v = 0), yaw KR1 (|u_r| + 1) r + KR2 r |r|. tau is the
pods' thrust (thrust_max(u_r)) along their thrust line, its force and its yaw moment about the
CoG. Heave, roll and pitch: the strips' buoyancy, the heave, roll and pitch damping, the
thrust's and the sway damping's roll and pitch moments, the squat moment, as in loads(). The
heading is psi, integrated from r; the rotation R takes its roll and pitch from the strips and
its heading from psi. The horizontal plane reads nothing from the sea but the share of the
weight it carries and the pods' immersion (both clamped to 1 while she floats), so on a sea
that keeps her afloat her track does not depend on the waves.

Open-loop directional stability (``drive.sway_yaw(u)``, pods amidships, the linear sway-yaw
pair at surge u): with N_v = 0 the Munk moment is the only yaw moment from sideslip, and the
pair is stable only while KV1 (u + 1) KR1 (u + 1) > (m + a11) (a22 - a11) u^2. The Otter X at
her design load (1030 kg) is directionally unstable above 0.98 m/s through the water: its
unstable root is +0.10 /s at 1.5 m/s, +0.20 at 2.0, +0.29 at 2.5 (the stable one -1.31, -1.65,
-1.99). Her heading needs a controller.
"""
import json
import math
import os

import numpy as np

USV_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "usv")

BUOY_MASK = 0b011                  # swell + mid band; cascade 2 is chop the hull ignores


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def orthonormal(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


_I3 = np.eye(3)


def turned(R, wx, wy, wz):
    """orthonormal(R @ rodrigues(w)), w = (wx, wy, wz): the rotation R turned by w, kept a rotation. To rounding
    the same, in a fraction of the time: the product of two rotations is one to rounding, and so close one Newton
    step of the polar factor is the SVD's."""
    th = math.sqrt(wx * wx + wy * wy + wz * wz)
    if th >= 1e-12:
        kx, ky, kz = wx / th, wy / th, wz / th
        s, c = math.sin(th), 1.0 - math.cos(th)
        R = R @ np.array(((1.0 - c * (ky * ky + kz * kz), c * kx * ky - s * kz, c * kx * kz + s * ky),
                          (c * kx * ky + s * kz, 1.0 - c * (kx * kx + kz * kz), c * ky * kz - s * kx),
                          (c * kx * kz - s * ky, c * ky * kz + s * kx, 1.0 - c * (kx * kx + ky * ky))))
    G = R.T @ R - _I3
    (g00, g01, g02), (_, g11, g12), (_, _, g22) = G.tolist()
    if max(abs(g00), abs(g01), abs(g02), abs(g11), abs(g12), abs(g22)) > 1e-6:      # set from outside: far from one
        return orthonormal(R)
    return R - 0.5 * (R @ G)


def quat_of(R):
    """(x, y, z, w) of a rotation matrix: a 3x3 array, or its three rows."""
    # on plain floats: nine reads of a numpy element cost more than the formula
    M = R.tolist() if isinstance(R, np.ndarray) else R
    (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = M
    t = r00 + r11 + r22
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        return ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
    i = max(range(3), key=lambda n: M[n][n])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + M[i][i] - M[j][j] - M[k][k]) * 2.0
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (M[j][i] + M[i][j]) / s
    q[k] = (M[k][i] + M[i][k]) / s
    q[3] = (M[k][j] - M[j][k]) / s
    return tuple(q)


def attitude(R):
    """Heading, pitch (bow up +) and roll (starboard down +), radians."""
    return (math.atan2(-R[2, 0], R[0, 0]), math.asin(max(-1.0, min(1.0, R[1, 0]))),
            math.atan2(-R[1, 2], R[1, 1]))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def slew(x, target, rate, dt):
    """x moved toward target at no more than rate: an actuator following its command."""
    return x + max(-rate * dt, min(rate * dt, target - x))


def sea_heights(ocean, xs, zs, mask):
    """The sea's height (m) at world (xs[i], zs[i]), float64: one call where the ocean has
    sample_heights (threepp's Ocean: exactly what sample_height gives at each point), else
    sample_height point by point (a stand-in sea)."""
    batched = getattr(ocean, "sample_heights", None)
    if batched is not None:
        return np.asarray(batched(xs, zs, mask), dtype=np.float64)
    return np.array([ocean.sample_height(float(x), float(z), mask) for x, z in zip(xs, zs)], dtype=np.float64)


# --------------------------------------------------------------------------- #
#  The hull on her strips
# --------------------------------------------------------------------------- #
class StripHull:
    """One boat on her Bonjean strips.

    boat       the name of <boat>_spec.json and <boat>_hydro.json
    load       a key of the spec's mass conditions (default: its design condition)
    spec_dir   the folder holding the two files (default USV_DIR)
    probe_z    half-breadth where each side's water is read (default: the spec's
               strip_model.probe_z, else 0.314 x the design waterline beam: the strip model
               heels the half-sections by the level change AT probe_z, so probe_z sets its
               roll stiffness, and 0.314 bwl reproduces the sjark's GM_T 1.39 m
               (sjark_hydro.json) under a known moment)
    excl       ocean hull footprint (half length, half beam, waterplane centre x) (default:
               the spec's strip_model.footprint, else half the design waterline length,
               0.42 x its beam, its LCF)
    mask       the ocean cascades she feels (default BUOY_MASK)

    drive      None: a soft DP holds surge, sway and yaw toward set_target() and leaves heave,
               pitch and roll free (assumed: ~0.35 rad/s horizontal, ~0.5 rad/s yaw, near
               critical; wn_xy, wn_yaw, zeta). A drive (drive_for(hull)): its loads move her."""

    def __init__(self, boat, ocean, load=None, *, spec_dir=None, probe_z=None, excl=None, mask=None):
        self.boat, self.ocean = boat, ocean
        spec_dir = spec_dir or USV_DIR
        with open(os.path.join(spec_dir, f"{boat}_spec.json"), encoding="utf-8") as fh:
            spec = json.load(fh)
        with open(os.path.join(spec_dir, f"{boat}_hydro.json"), encoding="utf-8") as fh:
            hydro = json.load(fh)
        self.spec = spec
        self.load = load = load or spec["mass"]["design_condition"]
        self.rho, self.g = hydro["rho"], hydro["g"]
        items = spec["mass"]["budget"] + spec["mass"]["conditions"][load]["extra"]
        m = sum(b["mass"] for b in items)
        self.mass = m
        self.cog = np.array([sum(b["mass"] * b["centroid"][i] for b in items) / m for i in range(3)])
        self.design = D = hydro["conditions"][load]
        gyr = spec["mass"]["gyradius"]
        rig = spec.get("strip_model", {})
        # Added mass and inertia as fractions (surge, heave, sway) and (roll, yaw, pitch): the
        # usual rough figures for a hull this shape, not a strip-theory result. A spec's
        # strip_model.roll_added replaces the roll figure (a catamaran's: see roll_zeta below).
        self.m_eff = m * (1.0 + np.array([0.05, 0.80, 0.60]))
        self.i_eff = m * np.array([gyr["roll"], gyr["yaw"], gyr["pitch"]]) ** 2 * (
            1.0 + np.array([rig.get("roll_added", 0.25), 0.30, 0.60]))
        # Bonjean strips: every station, both sides. The generator tabulated the starboard
        # half; port is its mirror.
        bj = hydro["bonjean"]
        xs = np.array(bj["station_x"])
        ns = len(xs)
        self.dx = bj["station_dx"]
        hs = np.array(bj["heights"])
        self.h0, self.dh, self.nh = hs[0], hs[1] - hs[0], len(hs)
        self.tab_a = np.vstack([bj["area_half"], bj["area_half"]])
        self.tab_z = np.vstack([bj["zc_half"], bj["zc_half"]])
        self.tab_y = np.vstack([bj["yc_half"], bj["yc_half"]])
        self.sx = np.concatenate([xs, xs])
        self.side = np.concatenate([np.ones(ns), -np.ones(ns)])
        self.row = np.arange(2 * ns)
        if probe_z is None:
            probe_z = rig["probe_z"] if "probe_z" in rig else 0.314 * D["bwl"]
        if excl is None:
            fp = rig.get("footprint")
            excl = ((fp["half_length"], fp["half_beam"], fp["x_centre"]) if fp
                    else (0.5 * D["lwl"], 0.42 * D["bwl"], D["lcf"]))
        self.probe_z, self.excl = probe_z, tuple(excl)
        self.mask = BUOY_MASK if mask is None else mask
        self.lowest = spec["principal"]["lowest_point_y"]
        # damping from the design hydrostatics: a fraction of critical on each axis. Roll's 0.15
        # is a monohull's; a spec's strip_model.roll_zeta replaces it (a catamaran rolls by
        # heaving her hulls against each other, so her roll takes about heave's fraction)
        rg = self.rho * self.g
        self.k_heave = rg * D["waterplane_area"]
        self.k_roll = rg * D["displacement_m3"] * D["gm_t"]
        self.k_pitch = rg * D["displacement_m3"] * D["gm_l"]
        self.c_heave = 2.0 * 0.35 * math.sqrt(self.k_heave * self.m_eff[1])
        self.c_roll = 2.0 * rig.get("roll_zeta", 0.15) * math.sqrt(self.k_roll * self.i_eff[0])
        self.c_pitch = 2.0 * 0.45 * math.sqrt(self.k_pitch * self.i_eff[2])
        self.drive = None
        self.wn_xy, self.wn_yaw, self.zeta = 0.35, 0.5, 0.9
        self.p = np.zeros(3)                   # CoG, world
        self.v = np.zeros(3)                   # CoG velocity, world
        self.R = np.eye(3)                     # vessel -> world
        self.w = np.zeros(3)                   # angular velocity, vessel frame
        self.water = np.zeros(2 * ns)
        self.pts = None                        # where self.water was read
        self.buoy = 0.0
        self.u = 0.0                           # surge speed going into the last substep
        self.balance = None                    # that substep's (vb, w, buoyancy moment, other moment), vessel frame
        self.target = (0.0, 0.0, 0.0)          # x, z, heading
        self.target_v = (0.0, 0.0, 0.0)        # vx, vz, heading rate
        self.target_a = (0.0, 0.0)             # feed-forward horizontal acceleration
        self.log = []
        # MANOEUVRING (opt-in): the 3-DOF horizontal plane in water-relative velocity
        self.manoeuvring = False
        self.current = np.zeros(3)             # uniform steady current, world (x east, z south), m/s
        self.nu_r = None                       # (u_r, v_r, r): body x ahead, y to starboard, r clockwise from above
        self.psi = 0.0                         # heading, rad clockwise from north (NED)

    # ---- the sea under her
    presampled = False                         # sample_hulls() has read the water for the next advance()

    def probe_points(self):
        """World XZ under each half-section's probe, at the CoG's height."""
        rel = np.zeros((len(self.sx), 3))
        rel[:, 0] = self.sx - self.cog[0]
        rel[:, 2] = self.side * self.probe_z - self.cog[2]
        return self.p + rel @ self.R.T

    def sample_water(self):
        pts = self.probe_points()
        self.take_water(pts, sea_heights(self.ocean, pts[:, 0], pts[:, 2], self.mask))
        return pts

    def take_water(self, pts, water):
        """The sea's heights at pts, her probe points (a subclass's own reading of them goes here)."""
        self.pts, self.water = pts, water

    def seat(self, x, z, heading):
        """Drop her on her design waterline and trim at (x, z), heading, at rest."""
        self.R = rot_y(heading) @ rot_z(math.radians(self.design["trim_deg"]))
        self.p = np.array([x, 0.0, z], float)          # the CoG; (x, z) is where she holds station
        self.sample_water()
        h0 = float(self.water.mean())
        rel = np.array([0.0, self.design["waterline_y_at_x0"], 0.0]) - self.cog
        self.p[1] = h0 - float(self.R[1] @ rel)
        self.v[:] = 0.0
        self.w[:] = 0.0
        self.nu_r = None                               # MANOEUVRING: taken from v, w and R at the next step
        self.target = (float(self.p[0]), float(self.p[2]), heading)

    def set_target(self, x, z, heading, vx=0.0, vz=0.0, rate=0.0, ax=0.0, az=0.0):
        self.target, self.target_v, self.target_a = (x, z, heading), (vx, vz, rate), (ax, az)

    def dp_loads(self, vb):
        """Vessel-frame force and moment of the DP: a horizontal PD toward the target (world),
        the target's velocity and acceleration fed forward, and the heave, roll and pitch damping."""
        (r00, r01, r02), (_, _, _), (r20, r21, r22) = self.R.tolist()
        (vx, _, vz), (w0, w1, w2), (px, _, pz) = self.v.tolist(), self.w.tolist(), self.p.tolist()
        tx, tz, th = self.target
        tvx, tvz, trate = self.target_v
        wn, ze = self.wn_xy, self.zeta
        k = self.mass * 1.3
        ax = k * (self.target_a[0] + wn * wn * (tx - px) + 2 * ze * wn * (tvx - vx))       # the DP's force, world
        az = k * (self.target_a[1] + wn * wn * (tz - pz) + 2 * ze * wn * (tvz - vz))
        hd = math.atan2(-r20, r00)             # attitude(R)[0]
        wy = self.wn_yaw
        M_yaw = self.i_eff[1] * (wy * wy * wrap(th - hd) + 2 * ze * wy * (trate - w1))
        # that force in the vessel's frame (R^T F), and the heave damping
        Fb = np.array((r00 * ax + r20 * az, -self.c_heave * vb[1] + (r01 * ax + r21 * az), r02 * ax + r22 * az))
        Mb = np.array((-self.c_roll * w0, M_yaw, -self.c_pitch * w2))
        return Fb, Mb

    def buoyancy(self):
        """The strips' buoyancy less the weight, world frame: (force, moment about the CoG, each
        half-section's immersed area). Sets self.buoy."""
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = self.R.tolist()
        cx, cy, cz = self.cog.tolist()
        side = self.side
        # buoyancy: each half-section at its own water level, in vessel y
        rx, rz = self.sx - cx, side * self.probe_z - cz
        yb = cy + (self.water - self.p[1] - r10 * rx - r12 * rz) / max(r11, 0.3)
        t = np.minimum(np.maximum((yb - self.h0) / self.dh, 0.0), self.nh - 1.001)      # np.clip, without its cost a call
        i = t.astype(np.intp)
        f = t - i
        k = self.row * self.tab_a.shape[1] + i      # the tables read flat: each half-section's row, then its height
        tab = self.tab_a.ravel()
        lo = tab.take(k)
        area = lo + (tab.take(k + 1) - lo) * f
        tab = self.tab_z.ravel()
        lo = tab.take(k)
        zc = lo + (tab.take(k + 1) - lo) * f
        tab = self.tab_y.ravel()
        lo = tab.take(k)
        yc = lo + (tab.take(k + 1) - lo) * f
        fb = self.rho * self.g * self.dx * area
        ay, az = yc - cy, side * zc - cz       # each part's arm from the CoG (rx ahead), turned to the world's x and z
        total = float(fb.sum())
        F = np.array((0.0, total - self.mass * self.g, 0.0))
        tau = np.array((-float((r20 * rx + r21 * ay + r22 * az) @ fb), 0.0, float((r00 * rx + r01 * ay + r02 * az) @ fb)))     # sum r x (0, fb, 0)
        self.buoy = total
        return F, tau, area

    def step(self, dt):
        """One substep: strip buoyancy + the DP's or the drive's loads, semi-implicit Euler."""
        if self.manoeuvring and self.drive is not None:
            return self.step_manoeuvring(dt)
        R, v, w = self.R, self.v, self.w
        F, tau, area = self.buoyancy()
        # on plain floats from here: numpy's cost a call on three numbers would be most of a substep
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = R.tolist()
        vx, vy, vz = v.tolist()
        # vessel-frame loads from everything but buoyancy and gravity, damping included
        vb = np.array((r00 * vx + r10 * vy + r20 * vz, r01 * vx + r11 * vy + r21 * vz, r02 * vx + r12 * vy + r22 * vz))
        self.u = vb[0]
        Fb, Mb = self.dp_loads(vb) if self.drive is None else self.drive.loads(vb, w, area)
        # integrate: forces in the vessel frame against the per-axis added mass
        (qx, qy, qz), (Fx, Fy, Fz) = tau.tolist(), F.tolist()
        tb = (r00 * qx + r10 * qy + r20 * qz, r01 * qx + r11 * qy + r21 * qz, r02 * qx + r12 * qy + r22 * qz)
        fb0, fb1, fb2 = np.asarray(Fb, float).tolist()
        mb0, mb1, mb2 = np.asarray(Mb, float).tolist()
        m0, m1, m2 = self.m_eff.tolist()
        a0 = (r00 * Fx + r10 * Fy + r20 * Fz + fb0) / m0
        a1 = (r01 * Fx + r11 * Fy + r21 * Fz + fb1) / m1
        a2 = (r02 * Fx + r12 * Fy + r22 * Fz + fb2) / m2
        self.balance = (vb, w, np.array(tb), Mb)
        vx += (r00 * a0 + r01 * a1 + r02 * a2) * dt
        vy += (r10 * a0 + r11 * a1 + r12 * a2) * dt
        vz += (r20 * a0 + r21 * a1 + r22 * a2) * dt
        self.v = np.array((vx, vy, vz))
        px, py, pz = self.p.tolist()
        self.p = np.array((px + vx * dt, py + vy * dt, pz + vz * dt))
        (w0, w1, w2), (i0, i1, i2) = w.tolist(), self.i_eff.tolist()
        h0, h1, h2 = i0 * w0, i1 * w1, i2 * w2                   # the angular momentum, vessel frame
        w0, w1, w2 = (w0 + (tb[0] + mb0 - (w1 * h2 - w2 * h1)) / i0 * dt, w1 + (tb[1] + mb1 - (w2 * h0 - w0 * h2)) / i1 * dt,
                      w2 + (tb[2] + mb2 - (w0 * h1 - w1 * h0)) / i2 * dt)
        self.w = np.array((w0, w1, w2))
        self.R = turned(R, w0 * dt, w1 * dt, w2 * dt)

    # ---- MANOEUVRING (opt-in)
    def mass_3dof(self):
        """(m11, m22, m66, a11, a22, a66): M = M_RB + M_A of the 3-DOF model, from the rig's added-mass
        fractions (m_eff, i_eff)."""
        return (self.m_eff[0], self.m_eff[2], self.i_eff[1], self.m_eff[0] - self.mass, self.m_eff[2] - self.mass,
                self.i_eff[1] - self.mass * self.spec["mass"]["gyradius"]["yaw"] ** 2)

    def current_ned(self):
        """hull.current as (north, east), m/s."""
        return -float(self.current[2]), float(self.current[0])

    def init_manoeuvring(self):
        """nu_r and psi from the rigid body's v, w and R (and the current)."""
        self.psi = 0.5 * math.pi - attitude(self.R)[0]
        cn, ce = self.current_ned()
        rn, re = -float(self.v[2]) - cn, float(self.v[0]) - ce
        c, s = math.cos(self.psi), math.sin(self.psi)
        self.nu_r = np.array([c * rn + s * re, -s * rn + c * re, -float(self.w[1])])

    def step_manoeuvring(self, dt):
        """One substep with the horizontal plane on the 3-DOF model in water-relative velocity
        (MANOEUVRING), heave, roll and pitch on the strips; semi-implicit Euler like step()."""
        if self.nu_r is None:
            self.init_manoeuvring()
        R, v, w = self.R, self.v, self.w
        F, tau, area = self.buoyancy()
        vb = R.T @ v
        self.u = vb[0]
        (X, Y, N), Fb, Mb = self.drive.loads_3dof(self.nu_r, vb, w, area)
        m11, m22, m66, a11, a22, _ = self.mass_3dof()
        u, vr, r = self.nu_r
        # M nu_r' = tau - C(nu_r) nu_r - D(nu_r) nu_r (D is in the drive's X, Y, N)
        u_n = u + (X + m22 * vr * r) / m11 * dt
        v_n = vr + (Y - m11 * u * r) / m22 * dt
        r_n = r + (N - (a22 - a11) * u * vr) / m66 * dt
        self.nu_r = np.array([u_n, v_n, r_n])
        psi = self.psi + r_n * dt
        # eta' = R(psi) nu_r + V_c
        cn, ce = self.current_ned()
        c, s = math.cos(psi), math.sin(psi)
        vn, ve = c * u_n - s * v_n + cn, s * u_n + c * v_n + ce
        # heave, roll and pitch: the strips and the drive's vertical loads, as step()
        tb = R.T @ tau
        Fv = R.T @ F + Fb
        tv = tb + Mb
        self.balance = (vb, w, tb, Mb)
        vy = float(v[1] + (R @ (Fv / self.m_eff))[1] * dt)
        self.v = np.array([ve, vy, -vn])
        self.p = self.p + self.v * dt
        Iw = self.i_eff * w
        wn = w + (tv - np.cross(w, Iw)) / self.i_eff * dt
        wn[1] = -r_n                                    # the yaw rate is the 3-DOF model's
        self.w = wn
        Rn = orthonormal(R @ rodrigues(wn * dt))
        self.R = rot_y(wrap(0.5 * math.pi - psi - attitude(Rn)[0])) @ Rn      # its heading is psi
        self.psi = psi

    def advance(self, dt, substeps=1):
        """Sample the (already rendered) sea (unless sample_hulls() just has), then step. Logs draft, trim, roll."""
        if self.presampled:
            self.presampled = False
        else:
            self.sample_water()
        for _ in range(substeps):
            self.step(dt / substeps)
        r = self.readout()
        self.log.append((r["draft"], r["trim"], r["roll"]))

    # ---- scene
    def place(self, obj):
        obj.position.set(*(self.p - self.R @ self.cog).tolist())
        obj.quaternion.set(*quat_of(self.R))

    def to_world(self, pv):
        """A vessel-frame point to world."""
        return self.p + self.R @ (np.asarray(pv, float) - self.cog)

    def footprint(self, target, on=True):
        """Give her hull footprint to the ocean, or to one of its vessels: the sea's own plane
        under her, least squares over the points the water was last read at. on=False takes the
        footprint away. Returns its centre (world) and the ocean's heading for her."""
        hl, hb, xc = self.excl
        fx, fy, fz = self.R[:, 0].tolist()
        yaw_ex = math.atan2(fx, fz)                  # the ocean's heading: forward = (sin, cos)
        c = self.to_world([xc, 0.0, 0.0])
        pts = self.pts if self.pts is not None else self.probe_points()
        # the plane h0 + gx dx + gz dz about the footprint's centre, by the normal equations taken about the
        # points' own mean: numpy's lstsq costs several times as much as all of this
        dx, dz = pts[:, 0] - c[0], pts[:, 2] - c[2]
        n = len(pts)
        mx, mz, mh = float(dx.sum()) / n, float(dz.sum()) / n, float(self.water.sum()) / n
        ex, ez, eh = dx - mx, dz - mz, self.water - mh
        sxx, sxz, szz = float(ex @ ex), float(ex @ ez), float(ez @ ez)
        det = sxx * szz - sxz * sxz
        if det > 1e-9 * sxx * szz:
            sxh, szh = float(ex @ eh), float(ez @ eh)
            gx, gz = (szz * sxh - sxz * szh) / det, (sxx * szh - sxz * sxh) / det
            h0 = mh - gx * mx - gz * mz
        else:                                        # the points on one line: lstsq's smallest solution
            h0, gx, gz = np.linalg.lstsq(np.stack([np.ones(len(pts)), dx, dz], axis=1), self.water, rcond=None)[0]
        target.hull_exclusion.set_pose(float(c[0]), float(c[2]), float(h0), yaw=yaw_ex,
                                       pitch=math.atan(gx * fx + gz * fz),
                                       roll=math.atan(gx * math.cos(yaw_ex) - gz * math.sin(yaw_ex)),
                                       half_length=hl if on else 0.0, half_beam=hb)
        return c, yaw_ex

    def readout(self):
        hd, pitch, roll = attitude(self.R)
        wl = float(self.water.sum()) / len(self.water)
        (r10, r11, r12), (cx, cy, cz) = self.R[1].tolist(), self.cog.tolist()
        low = float(self.p[1]) - r10 * cx + r11 * (self.lowest - cy) - r12 * cz      # to_world of her lowest point
        return {"heading": math.degrees(hd), "trim": math.degrees(pitch), "roll": math.degrees(roll),
                "draft": wl - low}

    def summary(self, skip=0):
        a = np.array(self.log[skip:]) if len(self.log) > skip else np.zeros((1, 3))
        return (f"{self.boat}: {self.mass:.0f} kg, draft {a[:, 0].mean():.3f} m (range {a[:, 0].min():.3f}"
                f"..{a[:, 0].max():.3f}), trim {a[:, 1].min():+.2f}..{a[:, 1].max():+.2f} deg, "
                f"roll {a[:, 2].min():+.2f}..{a[:, 2].max():+.2f} deg")


def sample_hulls(hulls):
    """Every hull's sample_water() with one call on each sea (and cascade mask) for all their points, before each
    one's advance(): a call a hull spends more in waking the sea's threads than in the sampling. A hull with a
    sample_water or an advance of its own is left to read for itself."""
    batches = {}
    for h in hulls:
        if (isinstance(h, StripHull) and type(h).sample_water is StripHull.sample_water and type(h).advance is StripHull.advance
                and not {"sample_water", "advance"} & vars(h).keys()):
            batches.setdefault((id(h.ocean), h.mask), []).append((h, h.probe_points()))
    for batch in batches.values():
        ocean, mask = batch[0][0].ocean, batch[0][0].mask
        pts = np.concatenate([p for _, p in batch])
        water = sea_heights(ocean, pts[:, 0], pts[:, 2], mask)
        end = 0
        for h, p in batch:
            start, end = end, end + len(p)
            h.take_water(p, water[start:end])
            h.presampled = True


# --------------------------------------------------------------------------- #
#  The drives: the boat's own half. Propulsion and the manoeuvring terms, the
#  helm, the actuator nodes. What her propulsors leave on the water is her Wash's.
#
#  loads() returns the vessel-frame force and the moment about the CoG from
#  everything but buoyancy and gravity, damping included. The hydrostatics are
#  the tables; the manoeuvring is a lumped sketch tuned to the boat's top speed.
# --------------------------------------------------------------------------- #
class _Loads:
    """Point loads summed into a force and a moment about the CoG, vessel frame."""

    def __init__(self, cog):
        self.cog, self.F, self.M = cog, np.zeros(3), np.zeros(3)

    def add(self, force, at):
        self.F = self.F + force
        self.M = self.M + np.cross(np.asarray(at) - self.cog, force)


class Drive:
    """A boat's propulsion. The helm writes throttle_cmd (throttle_min..1) and steer_cmd
    (-steer_max..steer_max, + to starboard); tick() slews the actuators after them.

    Every drive has: u_top (m/s), throttle_min, steer_max, deep_pts (the low points a draft is
    measured to, vessel frame) and solver_draft (the hydrostatic solver's draft to them)."""

    throttle_min = 0.0

    def __init__(self, hull):
        self.hull = hull
        self.throttle = self.throttle_cmd = 0.0
        self.steer = self.steer_cmd = 0.0
        self.nodes = {}
        self.wet = 0.0                         # 0..1, how much of her weight the sea carried at the last loads()

    def _state(self, vb):
        """Surge, heave, sway, and how far she is afloat, upright, trimmed and heeled."""
        h, R = self.hull, self.hull.R
        u, heave, sway = vb
        self.wet = wet = min(max(h.buoy / (0.35 * h.mass * h.g), 0.0), 1.0)
        upright = min(max(R[1, 1] * 2.0, 0.0), 1.0)
        trim_deg = math.degrees(math.asin(max(-1.0, min(1.0, R[1, 0]))))
        roll = math.atan2(-R[1, 2], R[1, 1])
        return u, heave, sway, wet, upright, trim_deg, roll

    def loads_3dof(self, nu_r, vb, w, area):
        raise NotImplementedError(f"{type(self).__name__} has no 3-DOF manoeuvring loads (MANOEUVRING: the pods have)")

    def thrusts(self, u):
        """Her propulsors at surge speed u, each as (name, where it is, the force it puts on the
        boat (N), its disc's or nozzle's radius, is it a jet), the first two in the vessel frame.
        Wash turns these into races on the water. A drive that is the hull's own reports what its
        actuators are doing; one that only follows a hull something else moves (a DP on a route)
        reports the thrust her speed takes."""
        return []

    def bind(self, root):
        """Find the actuator nodes under a loaded .glb's root. Returns self."""
        self.nodes = {k: root.get_object_by_name(n) for k, n in self.NODE_NAMES.items()}
        return self


class Waterjet(Drive):
    """The Mariner: a Hamilton-type jet. Thrust along the steerable nozzle, a reverse bucket that
    turns it round, a bow thruster for slow work; resistance with a planing hump and a planing
    lift, tuned so full throttle makes the brochure's 24 kn at about 4 deg of running trim."""

    NODE_NAMES = {"steer": "jet_steering", "bucket": "jet_reverse_bucket"}

    HUMP_U, HUMP_W, HUMP_R = 4.2, 1.8, 1600.0           # the planing hump
    TRIM_PLANE = math.radians(3.5)                      # running trim on the plane
    R_LIN = 80.0
    # Planing lift grows with speed AND with trim, and its centre of pressure slides
    # aft as the bow comes up; that is what makes a planing hull stable in pitch.
    # A lift fixed ahead of the CoG with a constant hump moment has no such brake:
    # the first version stood her on her transom at 30 deg and rolled her over.
    LIFT_MAX = 0.45                    # x weight, on the plane at LIFT_TRIM
    LIFT_TRIM = 5.0                    # deg of (trim + 1.5) that gives LIFT_MAX
    HUMP_M = 15000.0                   # bow-up moment at the hump (N m), gone by 8 deg of trim
    K_BANK = 1200.0                    # deep-V banks into a turn
    KV1, KV2 = 1500.0, 3000.0          # sway damping
    KR1, KR2 = 575.0, 32000.0          # yaw damping
    SWAY_Y = 0.35                      # height the lateral force acts at

    def __init__(self, hull):
        super().__init__(hull)
        spec = hull.spec
        jet = spec["propulsion"]["waterjet"]
        self.t_bollard = jet["bollard_thrust_n"]
        self.u_top = spec["propulsion"]["top_speed_mps"]
        self.jet_at = np.array(jet["thrust_point"])
        self.nozzle_r = jet["tailpipe"]["radius"][0]
        self.steer_max = math.radians(jet["steering"]["limit_deg"])
        self.bucket_max = math.radians(jet["reverse_bucket"]["limit_deg"][1])
        self.bt = spec["propulsion"]["bow_thruster"]
        self.bt_at = np.array(self.bt["position"])
        self.bucket = self.bucket_cmd = 0.0             # 0 raised (ahead) .. 1 across the jet
        self.thruster = 0.0                             # bow thruster, -1 .. 1 (+ pushes the bow to starboard)
        u_top = self.u_top
        # Full throttle balances resistance plus the weight's pull along a hull trimmed
        # TRIM_PLANE at U_TOP, so she makes the brochure's 24 kn.
        self.r_quad = (self.thrust_max(u_top) - hull.mass * hull.g * math.sin(self.TRIM_PLANE)
                       - self.R_LIN * u_top) / u_top ** 2
        # Up on the plane she rides the narrow bottom of her V, where the waterline is
        # half as wide and the hydrostatic righting moment (~ breadth cubed) a quarter
        # of what it is at rest: measured in the first run, 2 kN m at 20 deg against
        # 8.8. A planing hull's roll stiffness comes from the planing surface instead:
        # the lift's centre moves toward the side that goes down. lift_roll_arm (m per
        # rad of roll) is sized so that dynamic stiffness matches the static one.
        self.lift_roll_arm = hull.k_roll / (hull.mass * hull.g * self.LIFT_MAX)
        self.aft = (hull.sx > -2.2) & (hull.sx < -1.4)  # the sections over the jet's intake
        ap = spec["appendages"]
        # the ends of the two flats that reach the lowest point: keel shoe and gondola
        self.deep_pts = np.array([[x, hull.lowest, 0.0] for x in (ap["keel_shoe"]["x_aft"], 1.66, ap["gondola"]["x_fwd"],
                                                                 ap["gondola"]["x_flat_aft"])])
        self.solver_draft = hull.design["draft_max"]

    def thrust_max(self, u):
        """A jet loses thrust with speed: bollard at rest, ~55 % of it at the top."""
        return self.t_bollard * (1.0 - 0.45 * min(max(u / self.u_top, 0.0), 1.3))

    def resistance(self, u):
        au = abs(u)
        return math.copysign(self.R_LIN * au + self.r_quad * au * au
                             + self.HUMP_R * math.exp(-((au - self.HUMP_U) / self.HUMP_W) ** 2), u)

    def loads(self, vb, w, area):
        """Hull resistance, planing lift, the jet, the bow thruster, damping."""
        h = self.hull
        cog = h.cog
        u, heave, sway, wet, upright, trim_deg, roll = self._state(vb)
        L = _Loads(cog)
        jet_wet = min(max(float(area[self.aft].sum()) / 0.25, 0.0), 1.0) * upright
        L.add(np.array([-self.resistance(u) * wet, -h.c_heave * heave, 0.0]), cog)
        L.add(np.array([0.0, 0.0, -(self.KV1 * (abs(u) + 1.0) * sway + self.KV2 * sway * abs(sway)) * wet]),
              (cog[0], self.SWAY_Y, cog[2]))
        lift = (h.mass * h.g * self.LIFT_MAX * smoothstep(2.5, 9.0, u) * wet * upright
                * min(max((trim_deg + 1.5) / self.LIFT_TRIM, 0.0), 1.4))
        x_cp = cog[0] + min(max(0.8 - 0.22 * (trim_deg - 2.0), -1.2), 1.0)
        z_cp = min(max(self.lift_roll_arm * roll, -0.8), 0.8)
        L.add(np.array([0.0, lift, 0.0]), (x_cp, cog[1], z_cp))
        t_ax = self.throttle * self.thrust_max(u) * (1.0 - 1.6 * self.bucket) * jet_wet
        d = self.steer
        L.add(t_ax * np.array([math.cos(d), 0.0, -math.sin(d)]), self.jet_at)
        L.add(np.array([0.0, 0.0, self.bt["thrust_n"] * self.thruster * max(0.0, 1.0 - abs(u) / 3.0) * wet]), self.bt_at)
        p_, r_, q_ = w                                  # roll, yaw, pitch rates (vessel X, Y, Z)
        Mb = L.M + np.array([-h.c_roll * p_ - self.K_BANK * u * r_ * wet,
                             -(self.KR1 * (abs(u) + 1.0) * r_ + self.KR2 * r_ * abs(r_)) * max(wet, 0.2),
                             -h.c_pitch * q_ + self.HUMP_M * math.exp(-((u - self.HUMP_U) / 2.0) ** 2) * wet
                             * min(max(1.0 - trim_deg / 8.0, 0.0), 1.0)])
        return L.F, Mb

    def thrusts(self, u):
        d = self.steer
        if self.hull.drive is self:
            t = self.throttle * self.thrust_max(u) * (1.0 - 1.6 * self.bucket)
        else:
            t = self.resistance(u)
        out = [("jet", self.jet_at, t * np.array([math.cos(d), 0.0, -math.sin(d)]), self.nozzle_r, True)]
        if abs(self.thruster) > 0.05:
            out.append(("bow_thruster", self.bt_at, np.array([0.0, 0.0, self.bt["thrust_n"] * self.thruster]),
                        self.bt["tunnel_radius"], False))
        return out

    def tick(self, dt):
        self.throttle = slew(self.throttle, self.throttle_cmd, 0.8, dt)
        self.steer = slew(self.steer, self.steer_cmd, self.steer_max / 0.7, dt)
        self.bucket = slew(self.bucket, self.bucket_cmd, 1.0 / 0.8, dt)

    def follow(self, u, yaw_rate, dt, full_rate=0.3, lock=math.radians(22.0)):
        """For a hull that something else moves (a DP on a route): the throttle her speed implies
        and the nozzle the turn implies, hard over at full_rate rad/s. A positive heading rate is
        a turn to port, a negative nozzle."""
        self.throttle = min(max(u / self.u_top, self.throttle_min), 1.0)
        self.steer = float(np.clip(-yaw_rate / full_rate, -1.0, 1.0)) * lock

    def pose(self):
        n = self.nodes
        if n.get("steer") is not None:
            n["steer"].rotation.y = self.steer
        if n.get("bucket") is not None:
            n["bucket"].rotation.z = self.bucket * self.bucket_max

    def status(self):
        return f"thr {self.throttle:.2f}  steer {math.degrees(self.steer):+5.1f}  bucket {self.bucket:.2f}"


class _Pods(Drive):
    """Two pods, one under each demihull of a displacement catamaran: friction and form drag,
    a mild wave-making hump at Froude number 0.45 on her waterline length, a squat moment at
    the hump. Full throttle on both pods balances the resistance at u_top. A pod pushes
    DIFF_GAIN more and the other as much less on the differential; astern (throttle below
    zero) gives the spec's fraction of the bollard thrust. A pod draws air when the aft
    sections on its side come out of the water.

    A subclass gives the per-boat figures and _setup()'s arguments."""

    NODE_NAMES = {"pod_port": "thruster_port", "pod_stbd": "thruster_stbd",
                  "rotor_port": "thruster_port_rotor", "rotor_stbd": "thruster_stbd_rotor"}
    throttle_min = -0.5                # the pods run astern
    DIFF_GAIN = 0.6
    K_BANK = 0.0                       # a catamaran heels out of a turn on the sway force alone

    def _setup(self, th, u_top, pontoon_z, pod_x, pod_y):
        h = self.hull
        D = h.design
        self.t_bollard = th["bollard_thrust_n"]            # per pod
        self.astern = th["astern_fraction"]
        self.u_top = u_top
        self.pontoon_z = pontoon_z
        self.pod_at = {side: np.array([pod_x, pod_y, s * pontoon_z]) for side, s in (("port", -1.0), ("stbd", 1.0))}
        self.spin = {"port": 0.0, "stbd": 0.0}             # the drawn rotors' angles
        self.hump_u = 0.45 * math.sqrt(h.g * D["lwl"])
        self.r_quad = (2.0 * self.thrust_max(u_top) - self.R_LIN * u_top
                       - self.HUMP_R * math.exp(-((u_top - self.hump_u) / self.HUMP_W) ** 2)) / u_top ** 2
        self.aft = {"port": (h.sx < self.AFT_X) & (h.side < 0), "stbd": (h.sx < self.AFT_X) & (h.side > 0)}
        self.pod_wet_area = 0.3 * float(h.tab_a[self.aft["stbd"], int(round((D["waterline_y_at_x0"] - h.h0) / h.dh))].sum())

    def thrust_max(self, u):
        """A pod loses thrust with speed: bollard at rest, 60 % of it at the top."""
        return self.t_bollard * (1.0 - 0.4 * min(max(u / self.u_top, 0.0), 1.3))

    def thrusts(self, u):
        line = self._thrust_line()
        out = []
        for side in ("port", "stbd"):
            if self.hull.drive is self:
                c = self.pod_command(side)
                t = c * (self.thrust_max(u) if c >= 0.0 else self.astern * self.t_bollard)
            else:
                t = 0.5 * self.resistance(u)
            out.append(("pod_" + side, self.pod_at[side], t * line, self.disc_r, False))
        return out

    def pod_command(self, side):
        """-1 (full astern) .. 1 (full ahead) for one pod."""
        return min(max(self.throttle + (self.DIFF_GAIN if side == "port" else -self.DIFF_GAIN) * self._diff(), -1.0), 1.0)

    def resistance(self, u):
        au = abs(u)
        return math.copysign(self.R_LIN * au + self.r_quad * au * au
                             + self.HUMP_R * math.exp(-((au - self.hump_u) / self.HUMP_W) ** 2), u)

    def loads(self, vb, w, area):
        """Hull resistance, the two pods, the squat moment, damping."""
        h = self.hull
        cog = h.cog
        u, heave, sway, wet, upright, trim_deg, roll = self._state(vb)
        L = _Loads(cog)
        L.add(np.array([-self.resistance(u) * wet, -h.c_heave * heave, 0.0]), cog)
        L.add(np.array([0.0, 0.0, -(self.KV1 * (abs(u) + 1.0) * sway + self.KV2 * sway * abs(sway)) * wet]),
              (cog[0], self.SWAY_Y, cog[2]))
        line = self._thrust_line()
        for side in ("port", "stbd"):
            c = self.pod_command(side)
            pod_wet = min(max(float(area[self.aft[side]].sum()) / self.pod_wet_area, 0.0), 1.0) * upright
            L.add(c * (self.thrust_max(u) if c >= 0.0 else self.astern * self.t_bollard) * pod_wet * line, self.pod_at[side])
        p_, r_, q_ = w                                  # roll, yaw, pitch rates (vessel X, Y, Z)
        Mb = L.M + np.array([-h.c_roll * p_,
                             -(self.KR1 * (abs(u) + 1.0) * r_ + self.KR2 * r_ * abs(r_)) * max(wet, 0.2),
                             -h.c_pitch * q_ + self.SQUAT_M * math.exp(-((abs(u) - self.hump_u) / self.HUMP_W) ** 2) * wet])
        return L.F, Mb

    def loads_3dof(self, nu_r, vb, w, area):
        """loads() for a hull on the 3-DOF manoeuvring model (MANOEUVRING): the same terms with the
        resistance, the sway and yaw damping and the pods' thrust taken on the water-relative surge,
        sway and yaw rate nu_r = (u_r, v_r, r) (body x ahead, y to starboard, r clockwise from above).
        Returns ((X, Y, N) in that frame, the vessel-frame force (heave), the vessel-frame moment
        (roll and pitch; its yaw is N))."""
        h = self.hull
        cog = h.cog
        u, v, r = (float(a) for a in nu_r)
        _, heave, _, wet, upright, trim_deg, roll = self._state(vb)
        L = _Loads(cog)
        x_res = -self.resistance(u) * wet
        L.add(np.array([0.0, 0.0, -(self.KV1 * (abs(u) + 1.0) * v + self.KV2 * v * abs(v)) * wet]),
              (cog[0], self.SWAY_Y, cog[2]))           # vessel z is starboard: sway v_r
        line = self._thrust_line()
        for side in ("port", "stbd"):
            c = self.pod_command(side)
            pod_wet = min(max(float(area[self.aft[side]].sum()) / self.pod_wet_area, 0.0), 1.0) * upright
            L.add(c * (self.thrust_max(u) if c >= 0.0 else self.astern * self.t_bollard) * pod_wet * line, self.pod_at[side])
        n_damp = -(self.KR1 * (abs(u) + 1.0) * r + self.KR2 * r * abs(r)) * max(wet, 0.2)
        p_, _, q_ = w                                   # roll and pitch rates (vessel X, Z)
        Fb = np.array([0.0, -h.c_heave * heave, 0.0])
        Mb = np.array([L.M[0] - h.c_roll * p_, 0.0,
                       L.M[2] - h.c_pitch * q_ + self.SQUAT_M * math.exp(-((abs(u) - self.hump_u) / self.HUMP_W) ** 2) * wet])
        return (x_res + L.F[0], L.F[2], n_damp - L.M[1]), Fb, Mb

    def sway_yaw(self, u):
        """The open-loop sway-yaw pair of the 3-DOF model at water-relative surge u, linearised about
        straight running with the pods amidships: (A, eigenvalues), x' = A x for x = (v_r, r)."""
        m11, m22, m66, a11, a22, _ = self.hull.mass_3dof()
        A = np.array([[-self.KV1 * (abs(u) + 1.0) / m22, -m11 * u / m22],
                      [-(a22 - a11) * u / m66, -self.KR1 * (abs(u) + 1.0) / m66]])
        return A, np.linalg.eigvals(A)

    def _spin(self, dt):
        for side in ("port", "stbd"):
            self.spin[side] = (self.spin[side] + self.ROTOR_RATE * self.pod_command(side) * dt) % (2.0 * math.pi)

    def follow(self, u, yaw_rate, dt, full_rate=0.3, lock=math.radians(22.0), spin=9.0):
        """For a hull that something else moves (a DP on a route): the throttle her speed implies,
        the rotors turned by the way made (spin rad per metre), and pods that steer turned as the
        turn implies."""
        self.throttle = min(max(u / self.u_top, self.throttle_min), 1.0)
        for side in ("port", "stbd"):
            self.spin[side] = (self.spin[side] + u * dt * spin) % (2.0 * math.pi)

    def pose(self):
        n = self.nodes
        for s in ("port", "stbd"):
            if n.get("rotor_" + s) is not None:
                n["rotor_" + s].rotation.x = self.spin[s]


class AzimuthPods(_Pods):
    """The Otter X: two rim-drive azimuth pods under the keel lines. Both steer to the helm's
    angle; diff_cmd (-1..1) moves thrust from one pod to the other and turns her on the spot.
    Tuned so full throttle makes 8 kn, an assumed figure until the vendor publishes one."""

    ROTOR_RATE = 30.0                  # rad/s of the drawn rotors at full thrust
    HUMP_W, HUMP_R = 1.0, 200.0
    R_LIN = 40.0
    SQUAT_M = 1400.0                   # bow-up moment at the hump (N m), about 1.5 deg of trim
    KV1, KV2 = 600.0, 1800.0           # sway damping: two hulls and their skegs broadside
    KR1, KR2 = 250.0, 7000.0           # yaw damping
    SWAY_Y = 0.2                       # height the lateral force acts at: mid-draft
    AFT_X = -1.5

    def __init__(self, hull):
        super().__init__(hull)
        spec = hull.spec
        th = spec["propulsion"]["thrusters"]
        duct = th["duct"]
        self._setup(th, spec["propulsion"]["demo_top_speed_kn"] * 0.5144, spec["pontoons"]["keel_z"],
                    duct["centre_xy"][0], duct["centre_xy"][1])
        self.steer_max = math.radians(th["helm_deg"])
        self.disc_r = duct["inner_r"]
        self.diff = self.diff_cmd = 0.0
        heel = min(spec["appendages"]["skeg"]["profile_xy"], key=lambda p: p[1])
        # skeg heels and duct bottoms, both sides
        self.deep_pts = np.array([[x, y, s * self.pontoon_z] for s in (-1.0, 1.0)
                                  for (x, y) in (heel, (duct["centre_xy"][0], duct["centre_xy"][1] - duct["outer_r"]))])
        self.solver_draft = hull.design["draft_max"]

    def _diff(self):
        return self.diff

    def _thrust_line(self):
        d = self.steer
        return np.array([math.cos(d), 0.0, -math.sin(d)])        # thrust line of both pods

    def tick(self, dt):
        self.throttle = slew(self.throttle, self.throttle_cmd, 0.8, dt)
        self.steer = slew(self.steer, self.steer_cmd, math.radians(60.0), dt)      # the pods slew at 60 deg/s
        self.diff = slew(self.diff, self.diff_cmd, 2.0, dt)
        self._spin(dt)

    def follow(self, u, yaw_rate, dt, full_rate=0.3, lock=math.radians(22.0), spin=9.0):
        """As _Pods.follow, and both pods hard over at full_rate rad/s. A positive heading rate is
        a turn to port, a negative pod angle."""
        super().follow(u, yaw_rate, dt, full_rate, lock, spin)
        self.steer = float(np.clip(-yaw_rate / full_rate, -1.0, 1.0)) * lock

    def pose(self):
        super().pose()
        n = self.nodes
        for s in ("port", "stbd"):
            if n.get("pod_" + s) is not None:
                n["pod_" + s].rotation.y = self.steer

    def status(self):
        return f"thr {self.throttle:+.2f}  steer {math.degrees(self.steer):+5.1f}  diff {self.diff:+.2f}"


class FixedPods(_Pods):
    """The Otter: two fixed pods under the pontoons' sterns. The helm is the thrust difference
    (steer is a fraction here, not an angle), so with the throttle at zero she turns on the
    spot. The Otter X's terms at her size, tuned so full throttle makes the vendor's 4.5 kn."""

    ROTOR_RATE = 60.0                  # rad/s of the drawn propellers at full thrust
    HUMP_W, HUMP_R = 0.5, 15.0
    R_LIN = 5.0
    SQUAT_M = 15.0                     # bow-up moment at the hump (N m), about half a degree of trim; the low thrust line adds more
    KV1, KV2 = 40.0, 330.0             # sway damping: two pontoons broadside
    KR1, KR2 = 6.0, 80.0               # yaw damping
    SWAY_Y = 0.1                       # height the lateral force acts at: mid-draft
    AFT_X = -0.6

    def __init__(self, hull):
        super().__init__(hull)
        spec = hull.spec
        th = spec["propulsion"]["thrusters"]
        self._setup(th, spec["propulsion"]["top_speed_kn"] * 0.5144, th["pod_z"],
                    th["strut_x"] + th["rotor"]["x"], th["pod_y"])
        self.steer_max = 1.0
        self.disc_r = th["rotor"]["blade_tip_r"]
        guard = th["guard"]
        low = min(y for (_, y) in guard["path_xy"])
        # the thruster guards' feet, both sides
        self.deep_pts = np.array([[x, y - guard["radius"], s * self.pontoon_z] for s in (-1.0, 1.0)
                                  for (x, y) in guard["path_xy"] if y == low])
        # the tables hold the pontoons alone, so the solver's own draft stops at the keel line;
        # this is its waterline taken down to the guards
        D = hull.design
        self.solver_draft = float((D["waterline_y_at_x0"] - math.tan(math.radians(D["trim_deg"])) * self.deep_pts[:, 0]
                                   - self.deep_pts[:, 1]).max())

    def _diff(self):
        return self.steer

    def _thrust_line(self):
        return np.array([1.0, 0.0, 0.0])

    def tick(self, dt):
        self.throttle = slew(self.throttle, self.throttle_cmd, 0.8, dt)
        self.steer = slew(self.steer, self.steer_cmd, 2.0, dt)
        self._spin(dt)

    def status(self):
        return f"thr {self.throttle:+.2f}  port {self.pod_command('port'):+.2f}  stbd {self.pod_command('stbd'):+.2f}"


DRIVES = {"mariner": Waterjet, "otterx": AzimuthPods, "otter": FixedPods}


def drive_for(hull):
    """The drive of hull's boat. It moves her once it is hull.drive; left off the hull (a boat
    on a DP) it still binds, follows and poses her actuator nodes."""
    if hull.boat not in DRIVES:
        raise KeyError(f"no drive for '{hull.boat}' (usv_rig.DRIVES has {', '.join(DRIVES)})")
    return DRIVES[hull.boat](hull)


# --------------------------------------------------------------------------- #
#  The sea around her: displacement footprint
# --------------------------------------------------------------------------- #
class Footprint:
    """A boat's footprint on the ocean: the water her hull displaces. What she leaves on the
    water, her races, her lane and her waves, is her Wash's.

    target   the ocean (its vessel 0), or ocean.vessel(i) where several boats share it"""

    def __init__(self, hull, target):
        self.hull, self.target = hull, target
        self.centre = None                     # the footprint's centre at the last update (world)

    def update(self, on=True):
        """After the hull's advance: her footprint. on=False takes it away. Returns her surge
        speed."""
        h = self.hull
        self.centre, _ = h.footprint(self.target, on)
        return float(h.R[:, 0] @ h.v)


# --------------------------------------------------------------------------- #
#  What she leaves ON the water: her races and her lane, in the ocean's wake field
# --------------------------------------------------------------------------- #
def race(thrust, advance, area, jet=False, rho=1025.0):
    """The speed of a propulsor's race THROUGH the water (m/s) from momentum theory: what a
    thrust (N) takes from a disc or a nozzle of `area` (m2) that the water meets at `advance`
    (m/s). A propeller is an actuator disc, T = 2 rho A (V + v) v, and its race far astern runs
    2 v faster than the water round it; a jet takes water in at V and throws it out at Vj,
    T = rho A Vj (Vj - V), and its race is Vj - V."""
    t, v = abs(thrust), max(advance, 0.0)
    if t <= 0.0 or area <= 0.0:
        return 0.0
    if jet:
        return 0.5 * (v + math.sqrt(v * v + 4.0 * t / (rho * area))) - v
    return math.sqrt(v * v + 2.0 * t / (rho * area)) - v


HULL_FOAM_PARTS = ("bow", "waterline", "transom")


def hull_foam_parts(boat, setting=None):
    """Which of a hull's own foam sources (Wash: bow, waterline, transom) are on for a boat, from
    the environment variable HULL_FOAM (or `setting`): a comma-separated list of boat names
    (her spec's name, e.g. mariner; "all" for every boat), each with all three or with only the
    ones named after a colon, e.g. "mariner" or "mariner:bow+transom". Unset: none, and every
    Wash leaves what it left before."""
    for item in (os.environ.get("HULL_FOAM", "") if setting is None else setting).split(","):
        name, _, parts = item.strip().partition(":")
        if name and name in (boat, "all"):
            return set(p for p in parts.split("+") if p in HULL_FOAM_PARTS) if parts else set(HULL_FOAM_PARTS)
    return set()


def hull_waves_on(boat, setting=None):
    """Whether a boat's weight is laid on the water at her draft rather than on its surface (Wash's
    WAVES_DRAFT): from the environment variable HULL_WAVES (or `setting`), a comma-separated list of
    boat names, or "all". Off by default: every Wash's waves as before."""
    names = [n.strip() for n in (os.environ.get("HULL_WAVES", "") if setting is None else setting).split(",")]
    return "all" in names or boat in names


def hull_thickness_on(boat, setting=None):
    """Whether a boat's waves come from her SHAPE rather than her weight (Wash.thickness_segments: thin-ship
    sources, a displacement ship's model, which raise the water at her bow): from the environment variable
    HULL_THICKNESS (or `setting`), a comma-separated list of boat names, or "all". Off by default: every
    Wash's waves as before."""
    names = [n.strip() for n in (os.environ.get("HULL_THICKNESS", "") if setting is None else setting).split(",")]
    return bool(boat) and ("all" in names or boat in names)


def jet_wake_on(boat, setting=None):
    """Whether a boat's waterjet race is drawn as a jet's churned water (Wash.JET_*) rather than as
    a propeller race's: from the environment variable JET_WAKE (or `setting`), a comma-separated
    list of boat names (her spec's name, e.g. mariner; "all" for every boat). Unset: no boat, and
    every Wash leaves what it left before. Only races marked as a jet's change (Drive.thrusts)."""
    names = [n.strip() for n in (os.environ.get("JET_WAKE", "") if setting is None else setting).split(",")]
    return bool(boat) and (boat in names or "all" in names)


class Wash:
    """What a boat leaves on the water behind her: a patch of the ocean's wake field that
    trails her, and her sources in it. Two kinds of producer, and neither knows the other:

      her propulsors   drive.thrusts(u). Each one's race is taken from its thrust (race()), run
                       down its own line until it has widened to the surface (it widens by
                       SPREAD of the way it has run; the boat has moved on meanwhile), and put
                       there as a source: the water moving at what is left of the race's speed,
                       turbulence a share of that, and air by how hard the race is for how
                       little water it has over it (w^2 / g d, a Froude number on its
                       submergence): none under about 1, bubbles above, a white film well above,
                       and a race that hard breaks the surface wider than it came up.
                       A second, fainter source lies over the disc itself: the race's air seen
                       through the water it has not yet come up through, so the mark starts at
                       her stern. A race is not steady, and where it surfaces wanders a part of
                       its own width (WANDER).
      her hulls        the turbulent water a hull drags astern: a lane a hull's breadth wide
                       from each stern, with no air in it until she is fast for her length.
                       And her WAVES, where the wake field has ripples
                       (ocean.wake_field.ripple_resolution): she bears down on the water with her
                       weight, laid out as her hulls carry it (the Bonjean strips at her design
                       waterline: a stretch of hull's share of the buoyancy, where its centroid
                       is, as wide as it is at the water, so a fine bow is a narrow load and a
                       catamaran is two), and the field's small linear sea makes of that the
                       waves a weight of that shape makes at her speed. No wave is drawn: at
                       rest she makes none, at speed the fan has the angle and the wavelengths
                       of that speed, and it bends where she turned.
                       Or, where HULL_THICKNESS names her (hull_thickness_on()), her waves come from her
                       SHAPE instead (thin-ship theory, a displacement ship's model): her sectional area
                       curve at her design waterline, cut into SEGMENTS stretches of equal area change,
                       each a source of -U dA m3/s at her surge U (thickness_segments()), and what her
                       transom leaves open closed by a sink spread over U^2 / g behind it. That pushes the
                       water aside, so it stands up at her bow, sinks along her shoulders and rises at
                       her stern, with no dent to take out; VesselWash's Waves::Thickness, constant for
                       constant.
      her hull's own   three sources more, each OFF unless HULL_FOAM names her (hull_foam_parts();
      foam             the switches bow, waterline and transom on a Wash):
                       bow        her bow wave where it breaks: at the shoulders, thrown out to
                                  the side, from a Froude number on the bow's draft
                       waterline  the water running up her side where the sea and her motion
                                  bring it up faster than a slamming threshold
                       transom    the stern lane's air and foam from a Froude number on her
                                  transom's immersion: a dry transom white, a wet one its eddy's
                                  milky water
      a catamaran      whose spec's hull names its demihull_z has her two hulls taken as two: a lane
                       from each demihull's stern as wide as that demihull is at the water, and her
                       bow wave broken off both sides of each demihull's bow, about its own
                       centreline (the Bonjean breadth is a whole demihull's, so half of it is the
                       half-breadth). A twin hull whose drive names pontoon_z instead (the Otters)
                       has her lanes placed by that.

    hull, drive   the boat; the drive need not be the one that moves her (see Drive.thrusts),
                  and None is a hull with no propulsor (a kayak: her paddle is put() by the scene)
    ocean         its wake field must be on (ocean.wake_field.resolution, before the first
                  render); on a sea that has none (GL) a Wash does nothing
    index         the patch of the wake field that is hers
    size          the patch's side (m): how much water astern she keeps. The patch has the
                  field's resolution whatever its size, so this also sets how fine her mark is
                  drawn (default 20 lengths of her, between 30 and 120 m)
    air           scales the air her propulsors take down (1 = as computed)
    ripples       the side (m) of the window her waves are kept in (default 10 lengths of her,
                  at least 16 m and at most her patch): the smaller, the finer they are drawn

    The scene clears the ocean's sources once a frame (ocean.clear_wake_sources()) and then
    updates every boat's Wash."""

    SPREAD = 0.3          # a race's radius grows by this much of the distance it has run
    TURBULENCE = 0.45     # rms turbulent speed of a race where it surfaces, as a share of its speed there
    EDDY = 2.4            # her patch's large eddies, in radii of her widest race at the surface
    WANDER = 0.45         # how far a race's surfacing point strays to either side, in its radii there
    STRIPS = 8            # stretches a side her weight is laid out in along her hulls
    SEGMENTS = 16         # stretches her sectional area curve is cut into (HULL_THICKNESS; VesselWash::kSegments)
    G = 9.81

    # ---- her hull's own foam (off unless HULL_FOAM names her)
    # Bow. The bow wave's height scales as Z = 2.2 (U^2 / g) tan(a) / (1 + F_D), F_D = U / sqrt(g D),
    # D the bow's draft and a its half entry angle at the water (Noblesse, Hendrix, Faul and Slutsky,
    # "Simple analytical expressions for the height, location and steepness of a ship bow wave",
    # J. Ship Res. 50(4), 2006). Whether it breaks goes with F_D: a wedge's bow wave in a flume
    # spills and plunges at F_D of about 2 and above (Waniewski, Brennen and Raichlen, J. Fluid Mech.
    # 452, 2002). Where between "none" and "breaking all the time" a hull sits is a LOOK CHOICE:
    BOW_FD = (1.3, 3.0)        # F_D where her bow wave starts to break, and where it breaks fully (by eye)
    BOW_FOAM = 0.35            # LOOK: the film's thickness where it breaks fully (the shade's foam reaches
                               # its full level at 0.40; less is lace through which the water shows)
    BOW_AIR = 0.15             # LOOK: the bubbles it takes down, fully broken
    BOW_TURB = 0.25            # rms turbulent speed of the broken water, as a share of her speed (assumed)
    # HULL_THICKNESS (_bow_regimes, VesselWash's kBowFoam / kBowAir): where a ship's overturning sheet lands the water
    # is white, not lace (by eye on Trollfjord at 15 knots, 2026-11-26; 0.6 read as a thin line from 100 m)
    BOW_SHEET_FOAM = 0.9       # LOOK
    BOW_SHEET_AIR = 0.45       # LOOK
    # The breaking crest moves out from her with her first divergent crest: over the ground at
    # U tan(19.47 deg), the Kelvin wedge's half angle, so the foam leaves her side as a V.
    KELVIN_TAN = 0.3536
    # Waterline. A hull's side meets the water hard when the two close at more than Ochi's slamming
    # threshold, v = 0.093 sqrt(g L) (Ochi, "Prediction of occurrence and severity of ship slamming
    # at sea", 5th ONR Symp. Naval Hydrodynamics, 1964); the water it throws up is white. Ochi's
    # criterion also asks that the bow have come out first; here only the speed is asked.
    OCHI = 0.093
    WL_STATIONS = 4            # stations a side along her waterline where the water is read
    WL_FOAM = 0.35             # LOOK: the film where the water closes twice the threshold or more
    WL_AIR = 0.15              # LOOK: and its bubbles
    WL_TAU = 0.08              # s, the closing speed's smoothing (the sea is read once a frame)
    WL_MEAN = 2.0              # s, the level the water stands at on her side, on average (her squat and
                               # running trim): only water above it counts as thrown up
    # Transom. A transom runs dry once U / sqrt(g T) is past about 2 to 4 (T its immersion; where in
    # that range goes with its breadth over T and the Reynolds number: Doctors, "Influence of the
    # transom-hollow length on wave resistance", 21st IWWWFB, 2006, and Maki, Doctors, Beck and
    # Troesch, "Hydrodynamics of the dry transom stern", 2006); below that, the water closes behind
    # it in a churning eddy that takes some air down and makes little foam.
    TR_DRY = (2.0, 4.0)        # F_T over which her transom clears (the literature's range)
    TR_EDDY = (0.9, 2.2)       # F_T over which the wet transom's eddy grows white (LOOK, by eye)
    TR_EDDY_AIR = 0.40         # LOOK: the eddy's bubbles at their most
    TR_EDDY_FOAM = 0.14        # LOOK: and its film: lace, never a sheet

    # ---- a waterjet's race (off unless JET_WAKE names her)
    # A jet that leaves its nozzle at or just under the surface is a plunging jet: where it meets the
    # water it takes air down once it is faster than about 1 m/s (the inception speed of air
    # entrainment by a plunging jet, 0.8 to 1.1 m/s: Ervine, McKeogh and Elsawy, "Effect of
    # turbulence intensity on the rate of air entrainment by plunging water jets", Proc. ICE 69(2),
    # 1980; Chanson, "Air bubble entrainment in turbulent water jets discharging into the
    # atmosphere", 1997). Most of that air is a bubble cloud UNDER the surface, which is what makes
    # a jet boat's wake milky and pale turquoise; what comes up breaks the surface as a film that is
    # dense only where the cloud is young (a whitecap's stage A, about a second) and lace after that
    # (stage B, which clears over a few seconds: Monahan and Lu, "Acoustically relevant bubble
    # assemblages and their dependence on meteorological parameters", IEEE J. Oceanic Eng. 15(4),
    # 1990). So the race is given much air and a film well short of a closed layer, and the film is
    # taken from the air the race has entrained rather than from its Froude number alone; the
    # wake field's own decay (a thin film clears first) then thins it astern.
    JET_VE = (0.8, 1.1)        # m/s: the race's speed over which a plunging jet starts to take air down
    JET_V_FULL = 4.0           # m/s: race speed at which its entrainment is taken as saturated (assumed)
    JET_AIR = 0.45             # LOOK: the bubble cloud at its densest (the shade lays 1 - exp(-1.8 a) of
                               # it in place of the water: 0.45 is a little over half, so the sea still shows)
    JET_FILM = 0.32            # LOOK: the film where the race boils up (the shade's foam level is
                               # (r - 0.05) / 0.35: 0.32 is ~0.77 where it is laid, and a thin film clears
                               # first, so a second astern it is lace and in three it is gone)
    JET_WIDEN = 1.6            # LOOK: the churned water is wider than the race's own footprint (its
                               # boil spreads sideways as it comes up), with the film over the middle

    def __init__(self, hull, drive, ocean, index, size=None, air=1.0, ripples=None):
        self.hull, self.drive, self.ocean = hull, drive, ocean
        self.patch = ocean.wake_patch(index) if hasattr(ocean, "wake_patch") else None
        self.index = index
        self.size = size or min(max(20.0 * hull.spec["principal"]["loa"], 30.0), 120.0)
        self.air = air
        self.ripple_size = min(self.size, ripples or max(10.0 * hull.spec["principal"]["loa"], 16.0))
        self.ripples = False                   # the wake field has ripples (read at each update)
        self.strips = None                     # her weight along her hulls (weight_strips(), once)
        self.last = {}                         # each producer's source point at the last update (world x, z)
        self.report = {}                       # each producer's last figures, for a readout
        self.t = 0.0
        self.put_names = set()                 # the scene's own producers that put() since the last update
        parts = hull_foam_parts(hull.boat)
        self.bow, self.waterline, self.transom = ("bow" in parts), ("waterline" in parts), ("transom" in parts)
        self.lines = None                      # her lines at the design waterline (hull_lines(), once)
        self.wl_state = None                   # the waterline stations' water levels, mean level and closing speed
        self.jet_wake = jet_wake_on(hull.boat) # JET_WAKE: her jet's race as a jet's churned water (JET_*)
        self.waves_draft = hull_waves_on(hull.boat)  # HULL_WAVES: her weight carried down to her draft
        self.thickness = hull_thickness_on(hull.boat)  # HULL_THICKNESS: her waves from her shape, not her weight
        self.segments = None                   # thickness_segments(), once: her stretches and her transom
        self.bowl = None                       # bow_lines(), once (HULL_THICKNESS: her bow wave breaking)
        # a catamaran (her spec's hull names demihull_z): her lanes and bow foam per demihull. A spec
        # with no hull section at all (the Otters': their floats are `pontoons`) names none.
        hull_spec = hull.spec.get("hull", {})
        self.demihulls = "demihull_z" in hull_spec
        self.demihull_z = float(hull_spec["demihull_z"]) if self.demihulls else 0.0

    def hull_lines(self):
        """Her lines at the design waterline, from the Bonjean tables (starboard half), vessel frame:
        station x, half-breadth at the water, keel height; and the stem, the shoulder (where the
        half-breadth first reaches half its most), the transom (the aftmost station that wide),
        the bow's mean draft and half entry angle."""
        h = self.hull
        t = min(max((h.design["waterline_y_at_x0"] - h.h0) / h.dh, 0.0), h.nh - 1.001)
        i = int(t)
        ns = len(h.sx) // 2
        xs = h.sx[:ns]
        b = (h.tab_a[:ns, i + 1] - h.tab_a[:ns, i]) / h.dh
        keel = np.array([h.h0 + h.dh * int(np.argmax(row > 1e-6)) for row in h.tab_a[:ns]])
        wl = h.design["waterline_y_at_x0"] - xs * math.tan(math.radians(h.design["trim_deg"]))
        wide = np.flatnonzero(b > 0.5 * float(b.max()))
        fwd = int(wide.max())                                    # the shoulder's station
        wet = np.flatnonzero(b > 0.01 * float(b.max()))
        x_stem = float(xs[wet.max()] + 0.5 * h.dx)
        x_sh = float(xs[fwd])
        bow = np.flatnonzero(xs >= x_sh)
        d_bow = float(np.mean(np.maximum(wl[bow] - keel[bow], 0.0)))
        return {"x": xs, "b": b, "keel": keel, "wl": wl, "x_stem": x_stem, "x_shoulder": x_sh,
                "b_all": np.diff(h.tab_a[:ns], axis=1) / h.dh,   # half-breadth at every station and height
                "b_shoulder": float(b[fwd]), "x_transom": float(xs[wide.min()] - 0.5 * h.dx),
                "keel_transom": float(keel[wide.min()]), "draft_bow": max(d_bow, 0.05),
                "tan_entry": float(b[fwd]) / max(x_stem - x_sh, 1e-3)}

    def _bow(self, u, texel):
        """Her bow wave where it breaks (BOW_*; with HULL_THICKNESS, _bow_regimes())."""
        if self.thickness:
            self._bow_regimes(max(u, 0.0), texel)
            return
        h, L = self.hull, self.lines
        U = max(u, 0.0)
        fd = U / math.sqrt(self.G * L["draft_bow"])
        # a catamaran: the tables' breadth is a whole demihull's, so its half-breadth is half of it
        half = 0.5 if self.demihulls else 1.0
        brk = smoothstep(self.BOW_FD[0], self.BOW_FD[1], fd)
        self.report["bow"] = {"F_D": fd, "breaking": brk,
                              "Z": 2.2 * U * U / self.G * half * L["tan_entry"] / (1.0 + fd)}
        if brk <= 1e-3:
            for n in [n for n in self.last if n.startswith("bow_")]:
                del self.last[n]
            return
        zb = self.report["bow"]["Z"]
        r = max(min(0.5 * zb, 0.4), 1.25 * texel)               # LOOK: the broken crest is about half its height wide
        nb = L["b_all"].shape[1]
        # the crest stands along her entry, from half way down it to the shoulder (two sources a side)
        for k, (x, share) in enumerate(((0.5 * (L["x_stem"] + L["x_shoulder"]), 0.8), (L["x_shoulder"], 1.0))):
            y = float(np.interp(x, L["x"], L["wl"]))
            # the wave runs up her flare to about its height and breaks off it there: the broken water
            # lands as far out as she is wide that high (seen from above, not under her flare)
            i0 = int(min(max((y - h.h0) / h.dh, 0), nb - 1))
            i1 = int(min(max((y + min(1.5 * zb, 0.8) - h.h0) / h.dh, i0 + 1), nb))
            bx = float(np.interp(x, L["x"], L["b_all"][:, i0:i1].max(axis=1))) * half
            # each side of the bow: about her centreline, or (a catamaran) both sides of each demihull's
            # bow about its own, the inner one thrown into the tunnel
            zc = self.demihull_z
            sides = ((("s", 1.0, 1.0), ("p", -1.0, 1.0)) if zc <= 0.0 else
                     (("so", 1.0, 1.0), ("si", 1.0, -1.0), ("pi", -1.0, -1.0), ("po", -1.0, 1.0)))
            for s, hull_side, face in sides:
                side = hull_side * face
                q = h.to_world([x, y, hull_side * zc + side * (bx + 0.6 * r)])   # on the water beside her, not under her
                out = h.R @ np.array([0.0, 0.0, side])
                v = out[[0, 2]] / max(float(np.linalg.norm(out[[0, 2]])), 1e-9) * (self.KELVIN_TAN * U)
                self._put(f"bow_{s}{k}", q[[0, 2]], v, r, self.BOW_FOAM * brk * share, self.BOW_AIR * brk * share,
                          self.BOW_TURB * U * brk, 0.5 * brk)

    def _bow_regimes(self, U, texel):
        """Her bow wave where it breaks, for a hull whose waves come from her shape (HULL_THICKNESS): VesselWash's
        bow (Waves::Thickness, bowFoam), constant for constant, on her bow's lines as it reads them (bow_lines()).
        Its height (Noblesse, Delhommeau, Guilbaud, Hendrix and Yang, J. Fluid Mech. 600, 2008): Z_b g / U^2 =
        2.2 tan a / ((1 + F) cos a), F = U / sqrt(g D), at most the 1/2 a steady bow wave can hold: past that
        (4.4 tan a / cos a > 1 + F) it is unsteady at U^2 / 2g, under it an overturning sheet; it breaks either
        way. Its broken water lands at sqrt(2 g Z_b) and takes air down as a plunging jet does (JET_VE,
        JET_V_FULL), over a crest half its height wide, laid thinner where the field's texel is wider than that.
        Along her entry from near her stem to her shoulder (a fifth of the way, half way, and at it), from her side
        outward (her sections' breadth, as VesselWash has it; not her flare's), moving out at U tan(19.47 deg)."""
        h = self.hull
        if self.bowl is None:
            self.bowl = self.bow_lines() or {}
        B = self.bowl
        if not B or not U > 0.0:
            self.report["bow"] = {}
            for n in [n for n in self.last if n.startswith("bow_")]:
                del self.last[n]
            return
        ta = B["tan_entry"]
        fd = U / math.sqrt(self.G * B["draft"])
        zn = 2.2 * ta * math.sqrt(1.0 + ta * ta) / (1.0 + fd)       # Z_b g / U^2 (1 / cos a = sqrt(1 + tan^2 a))
        zb = min(zn, 0.5) * U * U / self.G
        land = math.sqrt(2.0 * self.G * zb)
        air = smoothstep(self.JET_VE[0], self.JET_VE[1], land) * min(land / self.JET_V_FULL, 1.0)
        r = max(0.5 * zb, 1.25 * texel)
        brk = air * 0.5 * zb / r
        self.report["bow"] = {"F_D": fd, "Z": zb, "unsteady": zn > 0.5, "landing": land, "breaking": brk}
        if brk <= 1e-3:
            for n in [n for n in self.last if n.startswith("bow_")]:
                del self.last[n]
            return
        zc = self.demihull_z if self.demihulls else 0.0
        wl = h.design["waterline_y_at_x0"]
        entry = B["x_stem"] - B["x_shoulder"]
        # along her entry from near her stem to her shoulder, rising to her crest and past it
        for k, (x, share) in enumerate(((B["x_stem"] - 0.2 * entry, 0.6), (B["x_stem"] - 0.5 * entry, 0.9),
                                        (B["x_shoulder"], 1.0))):
            bx = float(np.interp(x, B["x"], B["b"]))
            # each side of her bow about her centreline, or (a catamaran) both sides of each demihull's bow; the
            # broken water from her side outward
            for j, z0 in enumerate((-zc, zc) if zc > 0.0 else (0.0,)):
                for side in (1.0, -1.0):
                    q = h.to_world([x, wl, z0 + side * (bx + r)])
                    out = h.R @ np.array([0.0, 0.0, side])
                    v = out[[0, 2]] / max(float(np.linalg.norm(out[[0, 2]])), 1e-9) * (self.KELVIN_TAN * U)
                    self._put(f"bow_{k}_{j}{'s' if side > 0.0 else 'p'}", q[[0, 2]], v, r,
                              self.BOW_SHEET_FOAM * brk * share, self.BOW_SHEET_AIR * brk * share, self.BOW_TURB * U * brk,
                              0.5 * brk)

    def _waterline(self, u, dt, texel):
        """The water thrown up her side where it closes on her hard (OCHI, WL_*)."""
        h, L = self.hull, self.lines
        xs = np.linspace(L["x_transom"] + 0.3, L["x_stem"] - 0.25, self.WL_STATIONS)
        bx = np.interp(xs, L["x"], L["b"])
        y = np.interp(xs, L["x"], L["wl"])
        pts = [h.to_world([xs[k], y[k], side * bx[k]]) for side in (1.0, -1.0) for k in range(len(xs))]
        qs = np.array(pts)
        lvl = sea_heights(self.ocean, qs[:, 0], qs[:, 2], h.mask) - qs[:, 1]
        if self.wl_state is None or dt <= 0.0:
            self.wl_state = {"lvl": lvl, "mean": lvl.copy(), "rate": np.zeros_like(lvl)}
            return
        st = self.wl_state
        raw = (lvl - st["lvl"]) / dt
        st["rate"] += (raw - st["rate"]) * min(dt / self.WL_TAU, 1.0)
        st["mean"] += (lvl - st["mean"]) * min(dt / self.WL_MEAN, 1.0)
        st["lvl"] = lvl
        vth = self.OCHI * math.sqrt(self.G * 2.0 * self.hull.excl[0])
        top = 0.0
        for n, q in enumerate(pts):
            side = 1.0 if n < len(xs) else -1.0
            name = f"wl_{n}"
            up = lvl[n] - st["mean"][n]
            k = smoothstep(vth, 2.0 * vth, float(st["rate"][n])) * smoothstep(0.0, 0.08, up)
            top = max(top, k)
            if k <= 1e-3:
                self.last.pop(name, None)
                continue
            r = max(0.18, 1.25 * texel)                          # LOOK: a sheet of water a hand or two wide
            out = h.R @ np.array([0.0, 0.0, side])
            o = out[[0, 2]] / max(float(np.linalg.norm(out[[0, 2]])), 1e-9)
            p = q[[0, 2]] + o * (0.6 * r)
            self._put(name, p, o * (0.5 * float(st["rate"][n])), r, self.WL_FOAM * k,
                      self.WL_AIR * k, 0.3 * float(st["rate"][n]) * k, k)
        self.report["waterline"] = {"threshold": vth, "closing_max": float(st["rate"].max()), "white": top}

    def clear(self):
        """Empty her patch and forget where her producers were (after she is seated elsewhere)."""
        if self.patch is not None:
            self.patch.size = 0.0
        self.last = {}

    def put(self, name, at, vel, radius, foam=0.0, aeration=0.0, turbulence=0.0, lane=0.0, push=0.0):
        """A source of any other producer of hers (a paddle's blade, an anchor going down): `at` a
        point and `vel` the water velocity it imparts over the ground, both in the vessel frame;
        `push` the force (N) it bears down on the water with, which is what makes waves.
        After update(), every frame the producer is at work; a frame without it ends its trail."""
        if self.patch is None or not self.patch.size > 0.0:
            return
        h = self.hull
        q = h.to_world(at)
        v = h.R @ np.asarray(vel, float)
        texel = self.size / max(self.ocean.wake_field.resolution, 1)
        self._put("put:" + name, q[[0, 2]], v[[0, 2]], max(radius, 1.25 * texel), foam, aeration, turbulence, lane,
                  push)
        self.put_names.add("put:" + name)

    def weight_strips(self):
        """Her weight along her hulls at the design waterline, from the Bonjean strips: a list of
        (x, z, share of her weight, radius, half length) in the vessel frame, starboard and port,
        at most STRIPS stretches a side. A stretch's radius is that of the gaussian with the
        spread of a load as wide as the hull is at the water there."""
        h = self.hull
        t = min(max((h.design["waterline_y_at_x0"] - h.h0) / h.dh, 0.0), h.nh - 1.001)
        i, f = int(t), t - int(t)
        ns = len(h.sx) // 2                                      # the starboard halves come first
        a = h.tab_a[:ns, i] + (h.tab_a[:ns, i + 1] - h.tab_a[:ns, i]) * f
        zc = h.tab_z[:ns, i] + (h.tab_z[:ns, i + 1] - h.tab_z[:ns, i]) * f
        b = (h.tab_a[:ns, i + 1] - h.tab_a[:ns, i]) / h.dh       # dA/dh: the half-section's breadth at the water
        wet = np.flatnonzero(a > 1e-4 * float(a.max()))
        out = []
        for g in np.array_split(wet, min(self.STRIPS, len(wet))):
            w = float(a[g].sum())
            x = 0.5 * float(h.sx[g[0]] + h.sx[g[-1]])            # the stretches tile her length
            z = float(zc[g] @ a[g]) / w
            r = 0.41 * float(b[g] @ a[g]) / w
            for side in (1.0, -1.0):
                out.append((x, side * z, 0.5 * w / float(a[wet].sum()), r, 0.5 * h.dx * len(g)))
        return out

    def strip_drafts(self):
        """Her draft at each weight strip's station (design waterline less keel), for WAVES_DRAFT."""
        h = self.hull
        L = self.lines if self.lines is not None else self.hull_lines()
        return [max(float(np.interp(x, L["x"], L["wl"] - L["keel"])), 0.0) for (x, z, share, r, half) in self.strips]

    def area_curve(self):
        """Her sectional area curve at her design waterline, stern to bow, as VesselWash takes its sections: (x, the
        immersed area of her whole section, her draft there, one hull's half-breadth at the water), from her aftmost
        wet station (a table's empty stations behind her are not her), with one more station half a spacing ahead
        of her foremost where her section is nothing, if the table has none there."""
        h = self.hull
        L = self.lines if self.lines is not None else self.hull_lines()
        t = min(max((h.design["waterline_y_at_x0"] - h.h0) / h.dh, 0.0), h.nh - 1.001)
        i, f = int(t), t - int(t)
        ns = len(h.sx) // 2
        area = 2.0 * (h.tab_a[:ns, i] + (h.tab_a[:ns, i + 1] - h.tab_a[:ns, i]) * f)
        half = 0.5 if self.demihulls else 1.0  # a catamaran's tables hold a whole demihull's breadth
        sec = sorted(zip(map(float, L["x"]), map(float, area), map(float, np.maximum(L["wl"] - L["keel"], 0.0)),
                         map(float, half * L["b"])))
        while sec and not sec[0][1] > 0.0:
            sec.pop(0)
        if len(sec) >= 2 and sec[-1][1] > 0.0:
            sec.append((sec[-1][0] + 0.5 * (sec[-1][0] - sec[-2][0]), 0.0, sec[-1][2], sec[-1][3]))
        return sec

    def bow_lines(self):
        """Her bow's lines from her area curve, as VesselWash reads them (Waves::Thickness): her stem half a station
        ahead of her foremost wet section, her shoulder the foremost wet section half her widest, the tangent of
        her entry's half angle from the one to the other, her bow's mean draft from her shoulder to her stem, and
        the curve's x and half-breadths for placing the broken water. None where they make no bow."""
        sec = self.area_curve()
        if len(sec) < 2:
            return None
        a_max = max(s[1] for s in sec)
        wet = [k for k, s in enumerate(sec) if s[1] > 1e-3 * a_max]
        if not wet:
            return None
        b_max = max(sec[k][3] for k in wet)
        stem = shoulder = None
        for k in reversed(wet):
            if stem is None:
                stem = k
            if sec[k][3] >= 0.5 * b_max:
                shoulder = k
                break
        if not b_max > 0.0 or stem is None or shoulder is None:
            return None
        n = len(sec)
        dx = sec[stem + 1][0] - sec[stem][0] if stem + 1 < n else (sec[stem][0] - sec[stem - 1][0] if stem > 0 else 0.0)
        x_stem, x_sh = sec[stem][0] + 0.5 * dx, sec[shoulder][0]
        draft = sum(max(sec[k][2], 0.0) for k in range(shoulder, stem + 1)) / max(stem - shoulder + 1, 1)
        if not (x_stem > x_sh and draft > 0.0):
            return None
        return {"x_stem": x_stem, "x_shoulder": x_sh, "draft": draft,
                "tan_entry": sec[shoulder][3] / max(x_stem - x_sh, 1e-3),
                "x": np.array([s[0] for s in sec]), "b": np.array([s[3] for s in sec])}

    def thickness_segments(self):
        """Her sectional area curve at her design waterline, from the Bonjean tables (both halves), as SEGMENTS
        sources of equal |dA|, stern to bow (VesselWash::thicknessSegments, constant for constant): a list of
        (x, dA, half length, radius, draft) in the vessel frame, dA the area her section gains along the
        stretch toward her bow (negative at her entry), and her aftmost wet section (x, area, draft,
        half-breadth), which they leave open (update() closes it). A stretch takes stations until it holds its
        share of |dA| and stops early where her section turns from narrowing to widening; it lies at the
        |dA|-weighted centroid of its intervals, as long as their spread, as wide as half her half-breadth
        there and as deep as her draft there."""
        sec = self.area_curve()
        if len(sec) < 2:
            return [], None
        total = sum(abs(b[1] - a[1]) for a, b in zip(sec[:-1], sec[1:]))
        if not total > 0.0:
            return [], None
        share = total / self.SEGMENTS
        out = []
        acc = dict(sum=0.0, w=0.0, wx=0.0, wxx=0.0, wb=0.0, wd=0.0, sign=0)

        def flush():
            if acc["w"] > 0.0:
                xc = acc["wx"] / acc["w"]
                var = max(acc["wxx"] / acc["w"] - xc * xc, 0.0)
                out.append((xc, acc["sum"], math.sqrt(3.0 * var), 0.5 * acc["wb"] / acc["w"], acc["wd"] / acc["w"]))
            acc.update(sum=0.0, w=0.0, wx=0.0, wxx=0.0, wb=0.0, wd=0.0, sign=0)

        for a, b in zip(sec[:-1], sec[1:]):
            dA = b[1] - a[1]
            w = abs(dA)
            if not w > 0.0:
                continue
            sg = -1 if dA < 0.0 else 1
            big = w > 0.02 * share             # a sliver of the other sign does not end a stretch
            if acc["w"] >= share * (1.0 - 1e-4) or (big and acc["sign"] != 0 and sg != acc["sign"]):
                flush()
            if acc["sign"] == 0 and big:
                acc["sign"] = sg
            m, l = 0.5 * (a[0] + b[0]), b[0] - a[0]
            acc["sum"] += dA
            acc["w"] += w
            acc["wx"] += w * m
            acc["wxx"] += w * (m * m + l * l / 12.0)
            acc["wb"] += w * 0.5 * (a[3] + b[3])
            acc["wd"] += w * 0.5 * (a[2] + b[2])
        flush()
        return out, sec[0]

    def _put(self, name, p, vel, radius, foam, aeration, turbulence, lane, push=0.0, axis=(0.0, 0.0), draft=0.0,
             flux=0.0):
        x0, z0 = self.last.get(name, (p[0], p[1]))
        if math.hypot(p[0] - x0, p[1] - z0) > 0.5 * self.size:
            x0, z0 = p[0], p[1]                # she was moved, not sailed
        if (push or flux) and self.ripples:
            # by position: arguments by name made this call five times as dear, and the boats put a hundred of them a frame
            self.ocean.add_wake_source(float(p[0]), float(p[1]), float(vel[0]), float(vel[1]), float(radius),
                                       float(foam), float(aeration), float(turbulence), float(lane), float(x0), float(z0),
                                       float(push), float(axis[0]), float(axis[1]), self.index, 0.0, max(float(draft), 0.0),
                                       float(flux))
        else:
            self.ocean.add_wake_source(float(p[0]), float(p[1]), float(vel[0]), float(vel[1]), float(radius),
                                       float(foam), float(aeration), float(turbulence), float(lane), float(x0), float(z0))
        self.last[name] = (float(p[0]), float(p[1]))

    def update(self, dt, on=True):
        """After the hull's advance: move her patch and add this frame's sources."""
        if self.patch is None:
            return
        if not on:
            self.clear()
            return
        h = self.hull
        # her state as plain floats: this runs for every boat every frame, and on two or three numbers numpy's
        # cost a call would be most of it
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = h.R.tolist()
        px, py, pz = h.p.tolist()
        vx, vy, vz = h.v.tolist()
        gx, gy, gz = h.cog.tolist()

        def world(a):                          # h.to_world
            x, y, z = float(a[0]) - gx, float(a[1]) - gy, float(a[2]) - gz
            return px + r00 * x + r01 * y + r02 * z, py + r10 * x + r11 * y + r12 * z, pz + r20 * x + r21 * y + r22 * z

        n = max(math.hypot(r00, r20), 1e-9)
        fx, fz = r00 / n, r20 / n              # her heading on the water
        loa = h.spec["principal"]["loa"]
        # she sits a length inside its leading edge; the rest of it lies astern
        back = 0.5 * self.size - 0.08 * self.size - loa
        self.patch.set(px - fx * back, pz - fz * back, float(self.size))
        texel = self.size / max(self.ocean.wake_field.resolution, 1)
        self.ripples = getattr(self.ocean.wake_field, "ripple_resolution", 0) > 0
        if self.ripples:                       # her waves' window: she sits a fifth of it inside its leading edge
            back = 0.3 * self.ripple_size
            self.patch.set_ripples(px - fx * back, pz - fz * back, float(self.ripple_size))
        self.t += dt
        for name in [n for n in self.last if n.startswith("put:") and n not in self.put_names]:
            del self.last[name]                # it was not put last frame: its trail has ended
        self.put_names = set()
        u = r00 * vx + r10 * vy + r20 * vz
        widest = 0.0

        for k, (name, at, force, r0, jet) in enumerate(self.drive.thrusts(u) if self.drive is not None else ()):
            ax, ay, az = float(force[0]), float(force[1]), float(force[2])
            t = math.sqrt(ax * ax + ay * ay + az * az)
            if t < 1e-3:
                self.last.pop(name, None)
                self.last.pop(name + "_disc", None)
                self.last.pop(name + "_film", None)
                continue
            dx = -(r00 * ax + r01 * ay + r02 * az) / t           # the race runs against the force (world)
            dz = -(r20 * ax + r21 * ay + r22 * az) / t
            n = max(math.hypot(dx, dz), 1e-9)
            dx, dz = dx / n, dz / n
            qx, qy, qz = world(at)
            depth = float(self.ocean.sample_height(qx, qz, h.mask)) - qy
            if depth < -r0:                                      # out of the water: it draws air and makes no race
                self.last.pop(name, None)
                self.last.pop(name + "_disc", None)
                self.last.pop(name + "_film", None)
                continue
            w = race(t, -(vx * dx + vz * dz), math.pi * r0 * r0, jet)
            if w < 0.02:
                self.last.pop(name, None)
                self.last.pop(name + "_disc", None)
                self.last.pop(name + "_film", None)
                continue
            cover = max(depth - r0, 0.0)                         # water over the top of the race where it starts
            run = cover / self.SPREAD                            # how far it runs before it has widened to the surface
            rs = r0 + self.SPREAD * run
            ws = w * r0 / rs                                     # momentum kept, spread over the wider race
            ts = run / max(0.5 * (w + ws), 1e-3)
            a, b = 1.7 * self.t + 2.4 * k, 3.1 * self.t + 4.1 * k
            stray = self.WANDER * rs * (math.sin(a) + 0.6 * math.sin(b)) / 1.6
            # where that water is when it gets there
            p = (qx - vx * ts + dx * run - dz * stray, qz - vz * ts + dz * run + dx * stray)
            fr = self.air * w * w / (self.G * max(cover, 0.02))
            aer = 1.0 - math.exp(-(fr / 2.5) ** 2)
            foam = 1.0 - math.exp(-max(fr - 1.5, 0.0) ** 2 / 20.0)
            turb = self.TURBULENCE * ws
            rs *= 1.0 + 0.25 * min(math.sqrt(fr), 6.0)           # a hard race breaks the surface wider than it arrived
            widest = max(widest, rs)
            if jet and self.jet_wake:                            # JET_*: a plunging jet's air, and a film taken from it
                x = smoothstep(self.JET_VE[0], self.JET_VE[1], w) * min(w / self.JET_V_FULL, 1.0) * aer
                aer = self.JET_AIR * x
                foam = self.JET_FILM * x * x                     # the film comes up where the cloud is dense
                widest = max(widest, self.JET_WIDEN * rs)
                self._put(name + "_film", p, (dx * ws, dz * ws), max(rs, 1.25 * texel), foam, 0.0, 0.0, 0.0)
                self._put(name, p, (dx * ws, dz * ws), max(self.JET_WIDEN * rs, 1.25 * texel), 0.0, aer, turb, min(turb / 0.05, 1.0))
                if os.environ.get("JET_WAKE_DEBUG") and int(self.t / 2.0) != int((self.t - dt) / 2.0):
                    print(f"[jetwake] {h.boat} t {self.t:.1f} u {u:.2f} race {w:.2f} cover {cover:.3f} fr {fr:.1f} "
                          f"rs {rs:.3f} air {aer:.3f} film {foam:.3f}", flush=True)
            else:
                self._put(name, p, (dx * ws, dz * ws), max(rs, 1.25 * texel), foam, aer, turb, min(turb / 0.05, 1.0))
            if run > 2.0 * r0:                                   # over the disc: its air, through the water above it
                self._put(name + "_disc", (qx, qz), (dx * (0.4 * w), dz * (0.4 * w)), max(1.3 * r0, 1.25 * texel), 0.0,
                          0.6 * aer * math.exp(-1.2 * cover), 0.0, 0.0)
            else:
                self.last.pop(name + "_disc", None)
            self.report[name] = {"thrust": t, "race": w, "at_surface": ws, "run": run, "froude": fr,
                                 "aeration": aer, "foam": foam}

        # her hulls: the water she drags, a lane from each stern
        hl, hb, xc = h.excl
        if (self.bow or self.waterline or self.transom or self.demihulls) and self.lines is None:
            self.lines = self.hull_lines()
        if self.demihulls:                                       # a catamaran: each demihull's own lane
            zs, rh = self.demihull_z, 0.5 * float(self.lines["b"].max())
        else:
            zs = getattr(self.drive, "pontoon_z", 0.0)
            rh = max(hb - zs, 0.1)                               # a hull's half-breadth at the water
        self.patch.eddy = float(max(self.EDDY * max(widest, rh), 4.0 * texel))
        fn = abs(u) / math.sqrt(self.G * 2.0 * hl)
        lane = smoothstep(0.15, 0.6, abs(u))
        if lane > 0.0:
            air = smoothstep(0.35, 0.85, fn)                     # a transom runs dry and white when she is fast for her length
            foam = smoothstep(0.45, 1.05, fn) * air
            turb = 0.07 * abs(u)
            if self.transom and u > 0.0:                         # TR_*: on her transom's own Froude number instead
                Lh = self.lines
                qx, qy, qz = world((Lh["x_transom"], Lh["keel_transom"], 0.0))
                tt = max(float(self.ocean.sample_height(qx, qz, h.mask)) - qy, 0.02)
                ft = u / math.sqrt(self.G * tt)
                dry = smoothstep(self.TR_DRY[0], self.TR_DRY[1], ft)
                eddy = smoothstep(self.TR_EDDY[0], self.TR_EDDY[1], ft) * (1.0 - dry)
                air = max(dry, self.TR_EDDY_AIR * eddy)
                foam = max(dry * dry, self.TR_EDDY_FOAM * eddy)
                turb = max(turb, 0.15 * u * eddy)                # the eddy churns at a share of her speed (assumed)
                self.report["transom"] = {"T": tt, "F_T": ft, "dry": dry, "eddy": eddy}
            for k, z in enumerate((-zs, zs) if zs > 0.0 else (0.0,)):
                qx, _, qz = world((xc - math.copysign(hl, u), h.design["waterline_y_at_x0"], z))
                self._put(f"hull_{k}", (qx, qz), (0.15 * vx, 0.15 * vz), max(rh, 1.25 * texel), foam, air, turb, lane)
        else:
            for k in range(2):
                self.last.pop(f"hull_{k}", None)

        # her hull's own foam (HULL_FOAM): the bow wave where it breaks, the water thrown up her side; a hull
        # whose waves come from her shape (HULL_THICKNESS) breaks her bow wave always, as VesselWash does
        if self.bow or self.thickness:
            self._bow(u, texel)
        if self.waterline:
            self._waterline(u, dt, texel)
        if os.environ.get("HULL_FOAM_DEBUG") and (self.bow or self.waterline or self.transom) and int(self.t / 2.0) != int((self.t - dt) / 2.0):
            print(f"[hullfoam] t {self.t:.1f} u {u:.2f}", {k: self.report.get(k) for k in ("bow", "waterline", "transom")}, flush=True)

        # HULL_THICKNESS: her shape pushing the water aside, what makes her waves (in place of her weight)
        if self.ripples and self.thickness:
            if self.segments is None:
                self.segments = self.thickness_segments()
            segs, tr = self.segments
            # a catamaran's area is both demihulls': half of each stretch to each, about its own centreline
            zs = (-self.demihull_z, self.demihull_z) if self.demihulls else (0.0,)
            wl = h.design["waterline_y_at_x0"]
            for k, (x, dA, half, r, d) in enumerate(segs):
                for j, z in enumerate(zs):
                    q = h.to_world([x, wl, z])
                    self._put(f"thick_{k}_{j}", q[[0, 2]], (0.0, 0.0), r, 0.0, 0.0, 0.0, 0.0,
                              axis=(fx * half, fz * half), draft=d, flux=-u * dA / len(zs))
            if tr is not None:                 # what her transom leaves open, closed over U^2 / g behind it (ASSUMED)
                l = max(u * u / self.G, tr[3])
                for j, z in enumerate(zs):
                    q = h.to_world([tr[0] - 0.5 * l, wl, z])
                    self._put(f"thick_close_{j}", q[[0, 2]], (0.0, 0.0), 0.5 * tr[3], 0.0, 0.0, 0.0, 0.0,
                              axis=(fx * (0.5 * l), fz * (0.5 * l)), draft=tr[2], flux=-u * tr[1] / len(zs))

        # her weight on the water, laid out along her hulls: what makes her waves
        elif self.ripples:
            if self.strips is None:
                self.strips = self.weight_strips()
                # WAVES_DRAFT (HULL_WAVES): a hull carries her weight down to her draft, and a load at depth
                # z makes waves of wavenumber k weaker by e^(-kz) (Havelock); spread over 0..T that is
                # (1 - e^(-kT)) / kT, which the wake field applies to each strip's push at its own draft.
                self.drafts = self.strip_drafts() if self.waves_draft else [0.0] * len(self.strips)
            wl = h.design["waterline_y_at_x0"]
            weight = h.mass * self.G
            for k, (x, z, share, r, half) in enumerate(self.strips):
                qx, _, qz = world((x, wl, z))
                self._put(f"weight_{k}", (qx, qz), (0.0, 0.0), r, 0.0, 0.0, 0.0, 0.0,
                          push=weight * share, axis=(fx * half, fz * half), draft=self.drafts[k])
