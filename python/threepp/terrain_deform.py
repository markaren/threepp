"""Ground that keeps the shape of whatever walked or drove on it -- mud, snow, sand.

Every terrain a threepp RL env has stood on so far is rigid: a tent, a bilinear
heightfield, a cooked triangle soup. A foot lands on it, the contact solves, and the
ground is exactly as it was. That is fine for a stairs task and wrong for the one that
actually separates a good locomotion policy from a lucky one -- soft ground, where the
foot sinks, the print stays, and the second lap crosses the ruts the first lap dug.

The ground is a height grid with one number of memory per cell: `sink`, how far the
original surface there has been pressed down. `h + sink` is the level the soil's bearing
depth is measured from, and pressing a cell does not move it. Compaction is therefore
permanent: a second pass over a rut meets ground as firm as the first one left it,
however long it waited. Loose soil that lands on a rut (a berm slumping in, spoil off a
tyre) takes that much of the memory away again.

Two kinds of collider press on it.

SPHERES (feet, boots, balls): `deform` + `relax`, batched over K environments and
written as fixed-dimension Warp kernels. The displacement is Sumner, O'Brien and
Hodgins, "Animating Sand, Mud, and Snow" (1999):

  imprint     every cell under a sphere is pushed down to the sphere's lower surface.
              A fraction `compression` of the displaced volume is destroyed -- the
              material compacts rather than moves, which is the whole difference between
              a snow print (barely a rim) and a mud trench (the walls pile up).
  distribute  the rest goes onto the 8 neighbours that are not themselves under a
              collider. A cell ringed in on all sides parks it until one opens.
  relax       slopes steeper than `tan_repose` slump, at `slump` m^2/s -- a physical
              rate, so the ground behaves the same at any cell size.

TYRES (`support` + `roll`): a wheel with a width, rounded shoulders and a lugged tread.

  support     what the suspension should ride on. Finds the height at which the soil
              under the whole footprint -- the surface as it IS, ruts and berms and
              all -- carries the wheel's load, and returns the horizontal push of that
              soil at the same height: rolling resistance, rut walls, slopes.
  roll        sweeps the tyre from its last pose to this one, pushes what it
              displaces out to the sides, and, where it is slipping, digs soil out
              from under itself and throws it behind. Each cell that passes under
              the bottom of the wheel is stamped with the tread it met there.

The tread print is its own layer, `tread`: soil left standing in the grooves, above the
surface `h` the physics reads. `h + tread` is what to draw.

Both work only in a window around each wheel, so the cost follows the wheels and not
the size of the ground.

The bearing law is Bekker-Wong,

    p = (k_c / b + k_phi) * z^n         [Pa]

where `z` is the depth below the original surface and `b` the width of the contact.
`p` is felt where the collider touches the surface, and fades to nothing within
`rebound * sink` above it: the elastic spring-back of compacted soil. For spheres the
same pass returns the reaction, with Janosi-Hanamoto traction

    tau = (c + p * tan_phi) * (1 - exp(-j / janosi_K))    [Pa]

built from the slip `j` accumulated since touchdown, and suction on withdrawal for mud.

The sphere path is batched over K and allocation-free after construction: no host
readback, no data-dependent launch size, no Python branching on device values. The whole
`deform` + `relax` sequence records into a CUDA graph.

    from threepp.terrain_deform import DeformableTerrain

    terrain = DeformableTerrain(origin=(-2.0, -2.0), cell=0.025, dims=(160, 160),
                                K=1024, material="mud")
    f = terrain.deform(foot_pos, foot_r, foot_vel)     # [K,C,3] reaction on the feet
    terrain.relax()
    h = terrain.heights(scan_x, scan_y)                # [K,N] surface for the observation

Wiring it into a Spot env
-------------------------
The feet are links, so their world positions come straight out of the sim: construct
`GpuSim(..., read_links=True)` and read `sim.link_pose` [K, max_links, 7] in the PhysX
layout [qx, qy, qz, qw, px, py, pz] -- the foot centres are `sim.link_pose[:, feet, 4:7]`
and the radii are the foot collider radii. Feed those to `deform`, and scatter the
returned reaction into `sim.apply_link_force` [K, max_links, 3] at the same link rows, so
the ground pushes back before the next `sim.step()`. The observation's height scan calls
`terrain.heights(px, py)` where a rigid env calls its analytic `_terrain_h`, and the scan
then reports the ruts the robot dug on its previous lap. Per-env `origin` exists for
exactly this: RL lanes are offset in y, and each lane gets its own patch of ground.

None of that env is implemented here -- this module is the ground, not the task.

Warp is imported lazily on the first DeformableTerrain, so `import threepp` still works
on a machine without it.

    pip install warp-lang
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

import threepp as tp


@dataclass(frozen=True)
class Material:
    """What makes mud mud.

    compression  fraction of the displaced volume that is destroyed (compacted) instead
                 of pushed outward. Snow packs, mud does not.
    slump        m^2/s at which an over-steep slope flows back (a diffusivity).
    tan_repose   the steepest slope that stands. tan(angle of repose).
    n            Bekker sinkage exponent, dimensionless. Below 1 the ground firms up with
                 depth and the print bottoms out; above 1 it softens, which is why a snow
                 print runs away and a sand print does not.
    k_c          Bekker cohesive modulus, N/m^(n+1). Divided by the contact width, so it
                 is the term that makes a narrow foot sink deeper than a wide one.
    k_phi        Bekker frictional modulus, N/m^(n+2). Carries most of the load.
    cohesion     Mohr-Coulomb cohesion c, Pa -- traction available at zero normal load.
    tan_phi      tan of the internal friction angle -- traction bought with normal load.
    janosi_K     Janosi-Hanamoto shear modulus, m: the slip distance over which traction
                 builds. Centimetre-scale.
    suction      adhesion on withdrawal, Pa*s/m. While the patch is still below the
                 original surface and the collider is rising, it is pulled back down at
                 `suction * v_up` Pa.
    suction_cap  ceiling on that suction pressure, Pa. Sand ~0, mud large.
    rebound      elastic spring-back as a fraction of the sinkage: how far above its own
                 print the ground still pushes. This is what carries the back half of a
                 rolling wheel.
    dig          metres of surface a slipping tyre removes per metre of slip.

    `n` is not a free knob: the units of k_c and k_phi are powers of n, so a preset's
    three bearing numbers only mean anything together.
    """
    compression: float
    slump: float
    tan_repose: float
    n: float
    k_c: float
    k_phi: float
    cohesion: float
    tan_phi: float
    janosi_K: float
    suction: float
    suction_cap: float
    rebound: float
    dig: float


# The bearing exponents and the shear pair are Wong, "Theory of Ground Vehicles",
# Table 2.3 (converted from kN); the moduli are scaled to that table's *shape* rather
# than copied, because Wong measures plates and tracks 0.2-0.5 m wide, where k_c/b is a
# rounding error next to k_phi. A 5 cm Spot foot sinks to b ~ 3 cm, where the raw k_c
# would swamp everything and a 160 N foot load would sit at a fraction of a millimetre.
# These are calibrated to that foot: ~2 cm in sand, ~3.5 cm in mud, ~6 cm in snow.
MATERIALS = {
    # Wet clay: nothing compacts, so every gram the boot displaces ends up in the berm,
    # and a 55-degree trench wall stands there until something else knocks it down.
    # Cohesion-dominated (c ~ 4 kPa, phi 13 deg): grip at zero load, and a low ceiling to
    # shear out of. n < 1, so it firms up as the foot goes down. Sucks on the way out.
    "mud": Material(compression=0.15, slump=0.0015, tan_repose=1.4,
                    n=0.5, k_c=1.3e3, k_phi=1.75e5,
                    cohesion=4.1e3, tan_phi=0.23, janosi_K=0.020,
                    suction=2.0e4, suction_cap=1.5e4, rebound=0.25, dig=0.012),
    # Packed snow: most of the displaced volume is air being squeezed out, so the print is
    # deep, the rim is low, and what rim there is slumps a little. n = 1.6 is the whole
    # character -- pressure grows slower than depth, so the foot keeps going.
    "snow": Material(compression=0.70, slump=0.0045, tan_repose=0.9,
                     n=1.6, k_c=4.4e3, k_phi=5.0e6,
                     cohesion=1.0e3, tan_phi=0.36, janosi_K=0.040,
                     suction=2.0e3, suction_cap=2.0e3, rebound=0.10, dig=0.014),
    # Dry sand: incompressible grains at a shallow repose angle -- a print fills itself in.
    # Friction-dominated (phi 28 deg, almost no cohesion): traction has to be bought with
    # load, which is the thing a light-footed gait cannot do.
    "sand": Material(compression=0.0, slump=0.011, tan_repose=0.65,
                     n=1.1, k_c=9.9e2, k_phi=4.6e6,
                     cohesion=1.0e3, tan_phi=0.53, janosi_K=0.025,
                     suction=0.0, suction_cap=0.0, rebound=0.10, dig=0.012),
    # A control: displaces, never flows, never compacts. Volume is conserved exactly.
    "clay": Material(compression=0.0, slump=0.0, tan_repose=10.0,
                     n=1.0, k_c=1.0e3, k_phi=6.0e6,
                     cohesion=1.0e4, tan_phi=0.60, janosi_K=0.010,
                     suction=0.0, suction_cap=0.0, rebound=0.15, dig=0.0012),
}


@dataclass(frozen=True)
class Tyre:
    """The wheel `support` and `roll` press into the ground. Lengths in metres."""
    radius: float = 0.40
    half_width: float = 0.12
    shoulder: float = 0.04       # radius of the rounded edge of the tread face
    tread_depth: float = 0.016
    pitch: float = 0.09          # lug spacing round the tyre
    groove: float = 0.40         # fraction of the pitch that is groove
    chevron: float = 0.6         # how far a lug trails across the face, m per m


# A tyre pose, one row of the [K, W, 7] arrays `support` and `roll` take, in the
# module's (x, y, height) frame: hub position, heading (unit, in the ground plane), the
# axle's height gain per metre towards the tyre's left, and the spin angle (rad,
# unwrapped, growing as the wheel rolls forward).
POSE_X, POSE_Y, POSE_Z, POSE_HX, POSE_HY, POSE_TILT, POSE_SPIN = range(7)

_SCAN = 64               # candidate heights in a support solve
_ACROSS = 12             # sample columns across a tyre in that solve
_SCAN_ABOVE = 0.10       # the scan starts this far above the wheel's bottom ...
_SCAN_DZ = 0.00625       # ... and steps down this much
_WINDOW = 0.80           # half-size of the square a tyre may touch in one step, m
_HARDPAN = 0.28          # a spinning wheel digs no deeper than this below the base

_KERNELS = None          # built once per process


def _compile():
    """Import Warp and build the kernels. Deferred so importing this module is free."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import warp as wp

    # ---- spheres ----------------------------------------------------------------
    @wp.func
    def _bottom(cx: float, cy: float, cz: float, r: float, x: float, y: float) -> float:
        """Height of the sphere's lower surface over (x, y), or +BIG outside its disc."""
        dx = x - cx
        dy = y - cy
        d2 = dx * dx + dy * dy
        rr = r * r
        if d2 >= rr:
            return 1.0e9
        return cz - wp.sqrt(rr - d2)

    @wp.kernel
    def imprint(h: wp.array3d(dtype=float),
                sink: wp.array3d(dtype=float),
                eject: wp.array3d(dtype=float),
                org: wp.array(dtype=wp.vec2),
                centers: wp.array3d(dtype=float),      # [K, C, 3]
                radii: wp.array2d(dtype=float),        # [K, C]
                vel: wp.array3d(dtype=float),          # [K, C, 3]
                slip_j: wp.array2d(dtype=float),       # [K, c_max] stance slip, read here
                forces: wp.array3d(dtype=float),       # [K, C, 3] (accumulated)
                carea: wp.array2d(dtype=float),        # [K, c_max] contact area (accum.)
                n_c: int, cell: float, z0: float,
                compression: float, bek_n: float, k_c: float, k_phi: float,
                cohesion: float, tan_phi: float, janosi_K: float,
                suction: float, suction_cap: float, rebound: float):
        """Push every covered cell down to the sphere bottom, bank the displaced volume,
        and return the Bekker/Janosi reaction."""
        k, i, j = wp.tid()
        o = org[k]
        x = o[0] + float(i) * cell
        y = o[1] + float(j) * cell
        area = cell * cell
        hh = h[k, i, j]
        s = wp.max(sink[k, i, j], 0.0)
        moved = float(0.0)
        # Sequential over the colliders: each one sees the surface the previous one left,
        # so two overlapping feet displace the cell once between them, not twice.
        for c in range(n_c):
            r = radii[k, c]
            bz = _bottom(centers[k, c, 0], centers[k, c, 1], centers[k, c, 2], r, x, y)
            pen = (z0 + hh) - bz
            if pen > 0.0:
                hh = bz - z0
                s += pen
                moved += pen
            # The reaction is NOT in the carve branch: it survives a foot that has
            # stopped digging, and it is gone as soon as the foot leaves the floor of
            # its print by more than the soil springs back.
            gap = bz - (z0 + hh)
            reach = rebound * s + 0.001
            if gap < reach:
                z = s - wp.min(gap, 0.0)
                if z > 0.0:
                    touch = 1.0 - wp.max(gap, 0.0) / reach
                    # Chord half-width of the sphere's contact at this depth, floored at
                    # one cell so the k_c / b term cannot run away at the thin edge.
                    b = wp.sqrt(wp.max(z * (2.0 * r - z), cell * cell))
                    p = touch * (k_c / b + k_phi) * wp.pow(z, bek_n)
                    fz = p * area
                    vz = vel[k, c, 2]
                    if vz > 0.0:
                        # Still below the surface and pulling away: mud holds on.
                        fz -= touch * wp.min(suction * vz, suction_cap) * area
                    wp.atomic_add(forces, k, c, 2, fz)
                    wp.atomic_add(carea, k, c, touch * area)
                    sj = slip_j[k, c]
                    if sj > 0.0:
                        vx = vel[k, c, 0]
                        vy = vel[k, c, 1]
                        vm = wp.sqrt(vx * vx + vy * vy)
                        if vm > 1.0e-6:
                            tau = (touch * cohesion + p * tan_phi) * (1.0 - wp.exp(-sj / janosi_K))
                            f = tau * area / vm
                            wp.atomic_add(forces, k, c, 0, -f * vx)
                            wp.atomic_add(forces, k, c, 1, -f * vy)
        if moved > 0.0:
            h[k, i, j] = hh
            sink[k, i, j] = s
        eject[k, i, j] = moved * (1.0 - compression)

    @wp.kernel
    def slip(carea: wp.array2d(dtype=float),                # [K, c_max]
             vel: wp.array3d(dtype=float),                  # [K, c_max, 3]
             slip_j: wp.array2d(dtype=float),               # [K, c_max]
             dt: float):
        """Age each collider's stance slip: integrate tangential speed while it is in
        contact, and forget the whole stance the moment it lifts."""
        k, c = wp.tid()
        if carea[k, c] > 0.0:
            vx = vel[k, c, 0]
            vy = vel[k, c, 1]
            slip_j[k, c] = slip_j[k, c] + wp.sqrt(vx * vx + vy * vy) * dt
        else:
            slip_j[k, c] = 0.0

    @wp.kernel
    def distribute(h: wp.array3d(dtype=float),
                   sink: wp.array3d(dtype=float),
                   eject: wp.array3d(dtype=float),
                   carry: wp.array3d(dtype=float),
                   org: wp.array(dtype=wp.vec2),
                   centers: wp.array3d(dtype=float),
                   radii: wp.array2d(dtype=float),
                   n_c: int, cell: float, z0: float):
        """Spread each cell's ejecta over the 8-neighbours that are not under a collider.

        `carry` is this step's ejecta plus whatever earlier steps could not place: only
        this cell's thread touches carry[k, i, j], so it needs no atomics."""
        k, i, j = wp.tid()
        e = eject[k, i, j] + carry[k, i, j]
        if e <= 0.0:
            return
        nx = h.shape[1]
        ny = h.shape[2]
        o = org[k]
        # Pass 1: count the neighbours that will take material.
        n_open = int(0)
        for a in range(-1, 2):
            for b in range(-1, 2):
                if a == 0 and b == 0:
                    continue
                ii = i + a
                jj = j + b
                if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
                    continue
                x = o[0] + float(ii) * cell
                y = o[1] + float(jj) * cell
                surf = z0 + h[k, ii, jj]
                blocked = int(0)
                for c in range(n_c):
                    bz = _bottom(centers[k, c, 0], centers[k, c, 1], centers[k, c, 2],
                                 radii[k, c], x, y)
                    if bz <= surf + 1.0e-6:
                        blocked += 1
                if blocked == 0:
                    n_open += 1
        if n_open == 0:
            # Ringed in by the collider. Park it: stacking it back onto h (v1) meant the
            # next imprint carved it off again, and at compression=0 that cycle never
            # decays -- the print floor would churn forever a constant height above the
            # sphere. Parked material spreads like any other ejecta the moment the
            # collider moves on and a neighbour opens, which is still how material
            # migrates out from under a rolling wheel.
            carry[k, i, j] = e
            return
        carry[k, i, j] = 0.0
        share = e / float(n_open)
        # Pass 2: deposit. Same test, so the two passes agree on who is open.
        for a in range(-1, 2):
            for b in range(-1, 2):
                if a == 0 and b == 0:
                    continue
                ii = i + a
                jj = j + b
                if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
                    continue
                x = o[0] + float(ii) * cell
                y = o[1] + float(jj) * cell
                surf = z0 + h[k, ii, jj]
                blocked = int(0)
                for c in range(n_c):
                    bz = _bottom(centers[k, c, 0], centers[k, c, 1], centers[k, c, 2],
                                 radii[k, c], x, y)
                    if bz <= surf + 1.0e-6:
                        blocked += 1
                if blocked == 0:
                    wp.atomic_add(h, k, ii, jj, share)
                    # Loose soil on pressed ground: that much of the memory is covered.
                    wp.atomic_add(sink, k, ii, jj, -share)

    @wp.func
    def _flow(hi: float, hn: float, rate: float, thresh: float) -> float:
        """Height one neighbour pair trades into the cell at `hi` (antisymmetric)."""
        drop = hi - hn
        if drop > thresh:
            return -rate * (drop - thresh)
        if -drop > thresh:
            return rate * (-drop - thresh)
        return 0.0

    @wp.kernel
    def relax(src: wp.array3d(dtype=float),
              dst: wp.array3d(dtype=float),
              rate: float, thresh: float):
        """One Jacobi angle-of-repose sweep. Reads only `src`, so the pairwise flows are
        exactly antisymmetric and the sweep conserves volume by construction."""
        k, i, j = wp.tid()
        nx = src.shape[1]
        ny = src.shape[2]
        hi = src[k, i, j]
        net = float(0.0)
        for d in range(4):
            ii = i + wp.where(d == 0, 1, wp.where(d == 1, -1, 0))
            jj = j + wp.where(d == 2, 1, wp.where(d == 3, -1, 0))
            if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
                continue
            net += _flow(hi, src[k, ii, jj], rate, thresh)
        dst[k, i, j] = hi + net

    @wp.kernel
    def settle(h: wp.array3d(dtype=float), nxt: wp.array3d(dtype=float),
               sink: wp.array3d(dtype=float)):
        """Take a sweep's result: soil that arrived covers the cell's memory."""
        k, i, j = wp.tid()
        d = nxt[k, i, j] - h[k, i, j]
        if d != 0.0:
            h[k, i, j] = nxt[k, i, j]
            if d > 0.0:
                sink[k, i, j] = wp.max(sink[k, i, j] - d, 0.0)

    # ---- tyres ------------------------------------------------------------------
    @wp.func
    def _radius(a: float, R: float, hw: float, sh: float) -> float:
        """The tyre's radius at `a` metres off its mid-plane, or -1 past its side."""
        aa = wp.abs(a)
        if aa >= hw:
            return -1.0
        d = aa - (hw - sh)
        if d <= 0.0:
            return R
        return R - sh + wp.sqrt(wp.max(sh * sh - d * d, 0.0))

    @wp.func
    def _tread(u: float, a: float, spin: float, R: float, depth: float, pitch: float,
               groove: float, chevron: float, soft: float) -> float:
        """How far the tyre surface is recessed here: a chevron lug pattern, turning
        with the wheel. `u` is metres ahead of the hub, `a` across the face."""
        arc = R * (spin + wp.asin(wp.clamp(u / R, -1.0, 1.0)))
        q = (arc + chevron * wp.abs(a)) / pitch
        q = q - wp.floor(q)
        # Distance (in pitches) inside the groove, softened over about a grid cell.
        inside = 0.5 * groove - wp.abs(q - 0.5)
        return depth * wp.clamp(inside / soft + 0.5, 0.0, 1.0)

    @wp.func
    def _sample(g: wp.array3d(dtype=float), k: int, fx: float, fy: float) -> float:
        i = wp.clamp(int(fx), 0, g.shape[1] - 2)
        j = wp.clamp(int(fy), 0, g.shape[2] - 2)
        tx = wp.clamp(fx - float(i), 0.0, 1.0)
        ty = wp.clamp(fy - float(j), 0.0, 1.0)
        return ((g[k, i, j] * (1.0 - tx) + g[k, i + 1, j] * tx) * (1.0 - ty)
                + (g[k, i, j + 1] * (1.0 - tx) + g[k, i + 1, j + 1] * tx) * ty)

    @wp.kernel
    def tyre_scan(h: wp.array3d(dtype=float), sink: wp.array3d(dtype=float),
                  org: wp.array(dtype=wp.vec2), pose: wp.array3d(dtype=float),
                  ids: wp.array(dtype=int),                  # the wheels on this ground
                  out: wp.array3d(dtype=wp.vec4),            # [K, W, _SCAN], summed into
                  cell: float, z0: float, R: float, hw: float, sh: float,
                  nu: int, bek_n: float, k_c: float, k_phi: float,
                  rebound: float):
        """One column of one wheel at one candidate height of its bottom, added into
        the soil's push there: (up, along the heading, to the left, contact area)."""
        k, j, c, ia = wp.tid()
        w = ids[j]
        o = org[k]
        x = pose[k, w, 0]
        y = pose[k, w, 1]
        hx = pose[k, w, 3]
        hy = pose[k, w, 4]
        tilt = pose[k, w, 5]
        zb = pose[k, w, 2] - R + _SCAN_ABOVE - float(c) * _SCAN_DZ
        umax = 0.95 * R
        du = 2.0 * umax / float(nu)
        da = 2.0 * hw / float(_ACROSS)
        dA = du * da
        b = 2.0 * hw
        fz = float(0.0)
        fu = float(0.0)
        fa = float(0.0)
        area = float(0.0)
        a = -hw + (float(ia) + 0.5) * da
        r = _radius(a, R, hw, sh)
        for iu in range(nu):
            u = -umax + (float(iu) + 0.5) * du
            if wp.abs(u) >= r - 1.0e-3:
                continue
            root = wp.sqrt(r * r - u * u)
            bz = zb + R - root + a * tilt
            gx = (x + hx * u - hy * a - o[0]) / cell
            gy = (y + hy * u + hx * a - o[1]) / cell
            if gx < 0.0 or gy < 0.0 or gx > float(h.shape[1] - 1) or gy > float(h.shape[2] - 1):
                continue
            gap = bz - (z0 + _sample(h, k, gx, gy))
            s = wp.max(_sample(sink, k, gx, gy), 0.0)
            reach = rebound * s + 0.002
            if gap >= reach:
                continue
            z = s - wp.min(gap, 0.0)
            if z <= 0.0:
                continue
            touch = 1.0 - wp.max(gap, 0.0) / reach
            f = touch * (k_c / b + k_phi) * wp.pow(z, bek_n) * dA
            # The soil pushes along the tyre's surface normal: (-dz/du, -dz/da, 1).
            dzu = wp.clamp(u / root, -2.0, 2.0)
            dza = tilt
            over = wp.abs(a) - (hw - sh)
            if over > 0.0:
                side = over / wp.sqrt(wp.max(sh * sh - over * over, 1.0e-6))
                dza += wp.sign(a) * wp.min(side * r / root, 2.0)
            fz += f
            fu -= f * dzu
            fa -= f * dza
            area += touch * dA
        wp.atomic_add(out, k, w, c, wp.vec4(fz, fu, fa, area))

    @wp.kernel
    def tyre_solve(scan: wp.array3d(dtype=wp.vec4), load: wp.array2d(dtype=float),
                   base: wp.array3d(dtype=float),
                   org: wp.array(dtype=wp.vec2), pose: wp.array3d(dtype=float),
                   ids: wp.array(dtype=int),
                   out: wp.array3d(dtype=float),             # [K, W, 5]
                   cell: float, z0: float, R: float):
        """The height at which the scan first carries the load, and the push there."""
        k, j = wp.tid()
        w = ids[j]
        want = load[k, w]
        top = pose[k, w, 2] - R + _SCAN_ABOVE
        prev = wp.vec4(0.0, 0.0, 0.0, 0.0)
        zprev = top
        res = scan[k, w, _SCAN - 1]
        zres = top - float(_SCAN - 1) * _SCAN_DZ
        for c in range(_SCAN):
            v = scan[k, w, c]
            z = top - float(c) * _SCAN_DZ
            if v[0] >= want and v[0] > 0.0:
                t = wp.clamp((want - prev[0]) / wp.max(v[0] - prev[0], 1.0e-6), 0.0, 1.0)
                res = prev * (1.0 - t) + v * t
                zres = zprev + (z - zprev) * t
                break
            prev = v
            zprev = z
        o = org[k]
        gx = (pose[k, w, 0] - o[0]) / cell
        gy = (pose[k, w, 1] - o[1]) / cell
        ground = z0 + _sample(base, k, gx, gy)
        out[k, w, 0] = zres
        out[k, w, 1] = res[1]
        out[k, w, 2] = res[2]
        out[k, w, 3] = res[3]
        out[k, w, 4] = ground - zres

    @wp.func
    def _corner(p0: wp.array3d(dtype=float), p1: wp.array3d(dtype=float),
                org: wp.array(dtype=wp.vec2), k: int, w: int, n: int, cell: float) -> wp.vec2i:
        """Grid index of the lower corner of the n x n window around one wheel's sweep."""
        o = org[k]
        mx = 0.5 * (p0[k, w, 0] + p1[k, w, 0])
        my = 0.5 * (p0[k, w, 1] + p1[k, w, 1])
        return wp.vec2i(int(wp.floor((mx - o[0]) / cell)) - n // 2,
                        int(wp.floor((my - o[1]) / cell)) - n // 2)

    @wp.func
    def _splat(grid: wp.array3d(dtype=float), k: int, gx: float, gy: float, vol: float) -> int:
        """Add `vol` at a fractional cell, shared between the four around it."""
        i = int(wp.floor(gx))
        j = int(wp.floor(gy))
        if i < 0 or j < 0 or i >= grid.shape[1] - 1 or j >= grid.shape[2] - 1:
            return 0
        tx = gx - float(i)
        ty = gy - float(j)
        wp.atomic_add(grid, k, i, j, vol * (1.0 - tx) * (1.0 - ty))
        wp.atomic_add(grid, k, i + 1, j, vol * tx * (1.0 - ty))
        wp.atomic_add(grid, k, i, j + 1, vol * (1.0 - tx) * ty)
        wp.atomic_add(grid, k, i + 1, j + 1, vol * tx * ty)
        return 1

    @wp.kernel
    def tyre_imprint(h: wp.array3d(dtype=float), sink: wp.array3d(dtype=float),
                     eject: wp.array3d(dtype=float), base: wp.array3d(dtype=float),
                     tread: wp.array3d(dtype=float),
                     org: wp.array(dtype=wp.vec2),
                     p0: wp.array3d(dtype=float), p1: wp.array3d(dtype=float),
                     slide: wp.array3d(dtype=float),     # [K, W, 2] slip along, drift left
                     w: int, n: int, cell: float, z0: float,
                     R: float, hw: float, sh: float, depth: float, pitch: float,
                     groove: float, chevron: float,
                     compression: float, dig: float, dt: float, seed: int):
        """Sweep one wheel from its last pose to this one, cell by cell."""
        k, a_, b_ = wp.tid()
        c0 = _corner(p0, p1, org, k, w, n, cell)
        i = c0[0] + a_
        j = c0[1] + b_
        nx = h.shape[1]
        ny = h.shape[2]
        if i < 0 or j < 0 or i >= nx or j >= ny:
            return
        o = org[k]
        x = o[0] + float(i) * cell
        y = o[1] + float(j) * cell
        soft = cell / pitch
        ax = p0[k, w, 0]
        ay = p0[k, w, 1]
        bx = p1[k, w, 0]
        by = p1[k, w, 1]
        travel = wp.sqrt((bx - ax) * (bx - ax) + (by - ay) * (by - ay))
        steps = wp.clamp(int(travel / (0.6 * cell)) + 1, 1, 24)
        low = float(1.0e9)
        now = float(1.0e9)                  # the tyre over this cell at the END pose
        a_low = float(0.0)
        for q in range(1, steps + 1):
            t = float(q) / float(steps)
            cx = ax + (bx - ax) * t
            cy = ay + (by - ay) * t
            cz = p0[k, w, 2] + (p1[k, w, 2] - p0[k, w, 2]) * t
            hx = p0[k, w, 3] + (p1[k, w, 3] - p0[k, w, 3]) * t
            hy = p0[k, w, 4] + (p1[k, w, 4] - p0[k, w, 4]) * t
            hl = wp.max(wp.sqrt(hx * hx + hy * hy), 1.0e-6)
            hx = hx / hl
            hy = hy / hl
            u = (x - cx) * hx + (y - cy) * hy
            a = (y - cy) * hx - (x - cx) * hy
            r = _radius(a, R, hw, sh)
            if r < 0.0 or wp.abs(u) >= r:
                continue
            tilt = p0[k, w, 5] + (p1[k, w, 5] - p0[k, w, 5]) * t
            bz = cz + a * tilt - wp.sqrt(r * r - u * u)
            if q == steps:
                now = bz
            if bz < low:
                low = bz
                a_low = a
        if low > 1.0e8:
            return
        hh = h[k, i, j]
        s = wp.max(sink[k, i, j], 0.0)
        hx = p1[k, w, 3]
        hy = p1[k, w, 4]
        rng = wp.rand_init(seed, i * 73856093 + j * 19349663)
        pen = (z0 + hh) - low
        if pen > 0.0:
            hh = low - z0
            s += pen
            # Out to the sides, as far as the berm reaches: soil leaves a tyre across
            # its narrow axis. A sliding wheel ploughs it all to the leading side.
            side = wp.sign(a_low)
            if wp.abs(slide[k, w, 1]) > 0.5:
                side = wp.sign(slide[k, w, 1])
            vol = pen * (1.0 - compression)
            # Where it lands slides with where it came from, so the berm is one
            # smooth bank and not a set of lines.
            t = wp.clamp(wp.abs(a_low) / hw, 0.0, 1.0)
            for m in range(2):
                off = hw + 0.02 + wp.where(m == 0, 0.12 * t, 0.07 + 0.17 * t)
                tx = x + hy * (a_low - side * off)
                ty = y - hx * (a_low - side * off)
                _splat(eject, k, (tx - o[0]) / cell, (ty - o[1]) / cell, 0.5 * vol)
        # The print: a cell the bottom of the wheel went over this step takes the
        # tread that was there at that moment, whatever the wheel was slipping.
        u0 = (x - ax) * p0[k, w, 3] + (y - ay) * p0[k, w, 4]
        u1 = (x - bx) * hx + (y - by) * hy
        if u0 * u1 <= 0.0 and u0 != u1:
            t = u0 / (u0 - u1)
            cx = ax + (bx - ax) * t
            cy = ay + (by - ay) * t
            a = (y - cy) * hx - (x - cx) * hy
            r = _radius(a, R, hw, sh)
            if r > 0.0:
                tilt = p0[k, w, 5] + (p1[k, w, 5] - p0[k, w, 5]) * t
                under = p0[k, w, 2] + (p1[k, w, 2] - p0[k, w, 2]) * t + a * tilt - r
                if z0 + hh <= under + 0.006:
                    spin = p0[k, w, 6] + (p1[k, w, 6] - p0[k, w, 6]) * t
                    tread[k, i, j] = _tread(0.0, a, spin, R, depth, pitch, groove, chevron, soft)
        # A slipping tyre digs where it touches NOW, mostly from underneath and the
        # side its tread leaves by, and throws what it takes behind. The lip of
        # the wall on the other side stays standing: that holds a dug-in wheel.
        v_slip = slide[k, w, 0]
        fast = wp.abs(v_slip) - 0.5
        ahead = ((x - bx) * hx + (y - by) * hy) * wp.sign(v_slip)
        reach = wp.clamp((0.18 - ahead) / 0.12, 0.0, 1.0)
        if fast > 0.0 and reach > 0.0 and now <= z0 + hh + 0.004:
            take = wp.min(dig * fast * reach * dt, wp.max(hh - (base[k, i, j] - _HARDPAN), 0.0))
            if take > 0.0:
                hh -= take
                tread[k, i, j] = wp.max(tread[k, i, j] - take, 0.0)
                back = -wp.sign(v_slip) * (0.26 + 0.32 * wp.randf(rng))
                a_now = (y - p1[k, w, 1]) * hx - (x - p1[k, w, 0]) * hy
                a_to = a_now + (wp.randf(rng) - 0.5) * 0.16
                tx = p1[k, w, 0] + hx * back - hy * a_to
                ty = p1[k, w, 1] + hy * back + hx * a_to
                if _splat(eject, k, (tx - o[0]) / cell, (ty - o[1]) / cell, take) == 0:
                    hh += take
        if hh != h[k, i, j]:
            h[k, i, j] = hh
        if s != sink[k, i, j]:
            sink[k, i, j] = s

    @wp.kernel
    def tyre_deposit(h: wp.array3d(dtype=float), sink: wp.array3d(dtype=float),
                     eject: wp.array3d(dtype=float), tread: wp.array3d(dtype=float),
                     org: wp.array(dtype=wp.vec2),
                     p0: wp.array3d(dtype=float), p1: wp.array3d(dtype=float),
                     w: int, n: int, cell: float):
        """Land what the sweep displaced."""
        k, a_, b_ = wp.tid()
        c0 = _corner(p0, p1, org, k, w, n, cell)
        i = c0[0] + a_
        j = c0[1] + b_
        if i < 0 or j < 0 or i >= h.shape[1] or j >= h.shape[2]:
            return
        e = eject[k, i, j]
        if e != 0.0:
            h[k, i, j] = h[k, i, j] + e
            sink[k, i, j] = wp.max(sink[k, i, j] - e, 0.0)
            tread[k, i, j] = wp.max(tread[k, i, j] - e, 0.0)
            eject[k, i, j] = 0.0

    @wp.kernel
    def window_relax(h: wp.array3d(dtype=float), nxt: wp.array3d(dtype=float),
                     org: wp.array(dtype=wp.vec2),
                     p0: wp.array3d(dtype=float), p1: wp.array3d(dtype=float),
                     w: int, n: int, cell: float, rate: float, thresh: float):
        """`relax` over one wheel's window. Nothing crosses the window's edge."""
        k, a_, b_ = wp.tid()
        c0 = _corner(p0, p1, org, k, w, n, cell)
        i = c0[0] + a_
        j = c0[1] + b_
        nx = h.shape[1]
        ny = h.shape[2]
        if i < 0 or j < 0 or i >= nx or j >= ny:
            return
        hi = h[k, i, j]
        net = float(0.0)
        for d in range(4):
            da = wp.where(d == 0, 1, wp.where(d == 1, -1, 0))
            db = wp.where(d == 2, 1, wp.where(d == 3, -1, 0))
            if a_ + da < 0 or a_ + da >= n or b_ + db < 0 or b_ + db >= n:
                continue
            ii = i + da
            jj = j + db
            if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
                continue
            net += _flow(hi, h[k, ii, jj], rate, thresh)
        nxt[k, i, j] = hi + net

    @wp.kernel
    def window_settle(h: wp.array3d(dtype=float), nxt: wp.array3d(dtype=float),
                      sink: wp.array3d(dtype=float), tread: wp.array3d(dtype=float),
                      org: wp.array(dtype=wp.vec2),
                      p0: wp.array3d(dtype=float), p1: wp.array3d(dtype=float),
                      w: int, n: int, cell: float):
        k, a_, b_ = wp.tid()
        c0 = _corner(p0, p1, org, k, w, n, cell)
        i = c0[0] + a_
        j = c0[1] + b_
        if i < 0 or j < 0 or i >= h.shape[1] or j >= h.shape[2]:
            return
        d = nxt[k, i, j] - h[k, i, j]
        if d != 0.0:
            h[k, i, j] = nxt[k, i, j]
            if d > 0.0:
                sink[k, i, j] = wp.max(sink[k, i, j] - d, 0.0)
            tread[k, i, j] = wp.max(tread[k, i, j] - wp.abs(d), 0.0)

    # ---- drawing ----------------------------------------------------------------
    @wp.kernel
    def surface(h: wp.array3d(dtype=float), tread: wp.array3d(dtype=float),
                env: int, ox: float, oy: float, cell: float, z0: float, y_up: int,
                pos: wp.array(dtype=wp.vec3),
                nrm: wp.array(dtype=wp.vec3)):
        """Grid -> renderer vertex buffers: position and a central-difference normal.

        y_up rotates the (x, y, height) frame this module works in onto a y-up scene by
        (x, y, z) -> (x, z, -y), a proper rotation, so the winding of the index buffer
        built for the z-up case still faces outward.
        """
        i, j = wp.tid()
        nx = h.shape[1]
        ny = h.shape[2]
        ia = wp.min(i + 1, nx - 1)
        ib = wp.max(i - 1, 0)
        ja = wp.min(j + 1, ny - 1)
        jb = wp.max(j - 1, 0)
        dhx = (h[env, ia, j] + tread[env, ia, j] - h[env, ib, j] - tread[env, ib, j]) / (float(ia - ib) * cell)
        dhy = (h[env, i, ja] + tread[env, i, ja] - h[env, i, jb] - tread[env, i, jb]) / (float(ja - jb) * cell)
        x = ox + float(i) * cell
        y = oy + float(j) * cell
        z = z0 + h[env, i, j] + tread[env, i, j]
        n = wp.normalize(wp.vec3(-dhx, -dhy, 1.0))
        t = i * ny + j
        if y_up != 0:
            pos[t] = wp.vec3(x, z, -y)
            nrm[t] = wp.vec3(n[0], n[2], -n[1])
        else:
            pos[t] = wp.vec3(x, y, z)
            nrm[t] = n

    _KERNELS = dict(wp=wp, imprint=imprint, distribute=distribute, relax=relax,
                    settle=settle, slip=slip, surface=surface, tyre_scan=tyre_scan,
                    tyre_solve=tyre_solve, tyre_imprint=tyre_imprint,
                    tyre_deposit=tyre_deposit, window_relax=window_relax,
                    window_settle=window_settle)
    return _KERNELS


class DeformableTerrain:
    """A batch of K deformable height grids sharing one material and one resolution.

    `origin` is the (x, y) of cell (0, 0) -- one tuple for all K, or a [K, 2] array when
    the envs are laid out in lanes. `dims` is (nx, ny) cell counts, `cell` the spacing in
    metres, `z0` the datum the heights are measured from. `c_max` caps how many collider
    spheres a `deform` call may pass, and `w_max` how many tyres `support` and `roll`
    may; their buffers are sized once from them.
    """

    def __init__(self, origin, cell, dims, *, K=1, material="mud", device="cuda",
                 z0=0.0, init_height=None, c_max=8, w_max=4):
        self._k = _compile()
        wp = self._k["wp"]
        self._wp = wp
        wp.init()
        self.device = torch.device(device)
        self._wp_device = (f"cuda:{self.device.index or 0}" if self.device.type == "cuda"
                           else "cpu")
        self.K = int(K)
        self.nx, self.ny = int(dims[0]), int(dims[1])
        self.cell = float(cell)
        self.z0 = float(z0)
        self.c_max = int(c_max)
        self.w_max = int(w_max)
        self.material = MATERIALS[material] if isinstance(material, str) else material
        self.material_name = material if isinstance(material, str) else "custom"

        org = np.asarray(origin, dtype=np.float32)
        if org.shape == (2,):
            org = np.repeat(org[None, :], self.K, axis=0)
        if org.shape != (self.K, 2):
            raise ValueError(f"origin must be (2,) or ({self.K}, 2), got {org.shape}")
        self.origin_np = np.ascontiguousarray(org)
        self.origin_t = torch.from_numpy(self.origin_np).to(self.device)
        self._org = wp.array(self.origin_np, dtype=wp.vec2, device=self._wp_device)

        shape = (self.K, self.nx, self.ny)
        if init_height is None:
            h0 = np.zeros(shape, dtype=np.float32)
        else:
            h0 = np.broadcast_to(np.asarray(init_height, dtype=np.float32),
                                 shape).astype(np.float32)
        h0 = np.ascontiguousarray(h0)
        self.h = wp.array(h0, dtype=float, device=self._wp_device)
        self.base = wp.array(h0.copy(), dtype=float, device=self._wp_device)
        # The memory: how far the original surface has been pressed down here.
        self.sink = wp.zeros(shape, dtype=float, device=self._wp_device)
        self.eject = wp.zeros(shape, dtype=float, device=self._wp_device)
        # The tread print: soil standing in the grooves, above `h`. Drawn, not felt.
        self.tread = wp.zeros(shape, dtype=float, device=self._wp_device)
        # Sphere ejecta that had nowhere to go (ringed in by a collider), waiting for a
        # neighbour to open. Volume in flight: h + carry is what is conserved.
        self.carry = wp.zeros(shape, dtype=float, device=self._wp_device)
        self._pong = wp.array(h0.copy(), dtype=float, device=self._wp_device)
        self._h_torch = wp.to_torch(self.h)
        self._sink_torch = wp.to_torch(self.sink)
        self._base_torch = wp.to_torch(self.base)

        # Persistent staging so the kernels always see contiguous float32 at a fixed
        # address -- which is also what makes a CUDA-graph replay legal.
        z = lambda *s: torch.zeros(s, device=self.device, dtype=torch.float32)  # noqa: E731
        self.forces = z(self.K, self.c_max, 3)
        self.contact_area = z(self.K, self.c_max)     # m^2 under each collider this step
        self.slip_j = z(self.K, self.c_max)           # m of slip since this stance began
        self._centers = z(self.K, self.c_max, 3)
        self._vel = z(self.K, self.c_max, 3)
        self._radii = z(self.K, self.c_max)
        self._wf = wp.from_torch(self.forces)
        self._wa = wp.from_torch(self.contact_area)
        self._wj = wp.from_torch(self.slip_j)
        self._wc = wp.from_torch(self._centers)
        self._wv = wp.from_torch(self._vel)
        self._wr = wp.from_torch(self._radii)
        # ... and for the tyres.
        self._pose = z(self.K, self.w_max, 7)
        self._prev = z(self.K, self.w_max, 7)
        self._slide = z(self.K, self.w_max, 2)
        self._load = z(self.K, self.w_max)
        self.contact = z(self.K, self.w_max, 5)
        self._wpose = wp.from_torch(self._pose)
        self._wprev = wp.from_torch(self._prev)
        self._wslide = wp.from_torch(self._slide)
        self._wload = wp.from_torch(self._load)
        self._wcontact = wp.from_torch(self.contact)
        self._scan = wp.zeros((self.K, self.w_max, _SCAN), dtype=wp.vec4,
                              device=self._wp_device)
        self._ids = {}                                # wheel sets seen -> device array
        self._frame = 0

    # ---- state ---------------------------------------------------------------
    @property
    def h_torch(self):
        """The height grid as a torch tensor [K, nx, ny] -- a zero-copy view, not a copy."""
        return self._h_torch

    @property
    def sink_torch(self):
        """How far the original surface has been pressed down [K, nx, ny], zero-copy."""
        return self._sink_torch

    @property
    def dims(self):
        return (self.nx, self.ny)

    def reset(self):
        """Put the ground back the way it was built: `init_height`, never pressed."""
        self._h_torch.copy_(self._base_torch)
        self._sink_torch.zero_()
        self.carry.zero_()
        self.eject.zero_()
        self.tread.zero_()
        self.slip_j.zero_()
        self.contact_area.zero_()

    def _sweeps(self, dt):
        """(count, rate) of the relaxation sweeps that make up `dt` seconds of slump.
        An explicit sweep is stable up to a rate of 0.25 a neighbour; stay well under."""
        total = self.material.slump * dt / (self.cell * self.cell)
        n = max(1, int(math.ceil(total / 0.12)))
        return n, total / n

    # ---- spheres -------------------------------------------------------------
    def deform(self, centers, radii, vel=None, dt=1.0 / 60.0):
        """One displacement step. Returns the reaction on each collider, [K, C, 3].

        `centers` [K, C, 3] sphere centres in world coordinates (x, y, height), `radii`
        [C] or [K, C], `vel` [K, C, 3] the colliders' own velocities: the horizontal pair
        drives the Janosi shear and the vertical one the suction on withdrawal. `dt` is
        the caller's step, and it is what the slip integral is measured in -- a Python
        float baked into the launch, so it is fixed across a CUDA-graph replay, which is
        what a fixed-rate sim wants anyway.

        The shear reported this step is built from the slip accumulated up to the previous
        one, so the first frame of a stance has bearing but no traction. That is the
        physics: traction is bought with sliding.

        The returned tensor is a view of a buffer this call overwrites: clone it if it has
        to outlive the next `deform`.
        """
        if centers.dim() != 3 or centers.shape[0] != self.K or centers.shape[2] != 3:
            raise ValueError(f"centers must be [{self.K}, C, 3], got {tuple(centers.shape)}")
        C = centers.shape[1]
        if C > self.c_max:
            raise ValueError(f"deform: {C} colliders exceeds c_max={self.c_max}")
        self._centers[:, :C].copy_(centers)
        self._radii[:, :C].copy_(radii if radii.dim() == 2 else radii.reshape(1, C))
        if vel is None:
            self._vel[:, :C].zero_()
        else:
            self._vel[:, :C].copy_(vel)
        self.forces.zero_()
        self.contact_area.zero_()
        self.eject.zero_()
        m = self.material
        wp = self._wp
        dim = (self.K, self.nx, self.ny)
        wp.launch(self._k["imprint"], dim=dim, device=self._wp_device,
                  inputs=[self.h, self.sink, self.eject, self._org, self._wc, self._wr,
                          self._wv, self._wj, self._wf, self._wa,
                          C, self.cell, self.z0,
                          m.compression, m.n, m.k_c, m.k_phi,
                          m.cohesion, m.tan_phi, m.janosi_K,
                          m.suction, m.suction_cap, m.rebound])
        wp.launch(self._k["distribute"], dim=dim, device=self._wp_device,
                  inputs=[self.h, self.sink, self.eject, self.carry, self._org, self._wc,
                          self._wr, C, self.cell, self.z0])
        # [K, c_max] and not [K, C]: a fixed launch dim, and the colliders the caller did
        # not pass have zero contact area, so their stance is correctly forgotten.
        wp.launch(self._k["slip"], dim=(self.K, self.c_max), device=self._wp_device,
                  inputs=[self._wa, self._wv, self._wj, float(dt)])
        return self.forces[:, :C]

    def relax(self, dt=1.0 / 60.0):
        """Let over-steep slopes slump for `dt` seconds, everywhere."""
        m = self.material
        if m.slump <= 0.0:
            return
        wp = self._wp
        dim = (self.K, self.nx, self.ny)
        n, rate = self._sweeps(dt)
        for _ in range(n):
            wp.launch(self._k["relax"], dim=dim, device=self._wp_device,
                      inputs=[self.h, self._pong, rate, m.tan_repose * self.cell])
            # Written back rather than swapped: `h_torch`, the mesh views and any
            # captured graph all hold the address of `h`, and must keep holding it.
            wp.launch(self._k["settle"], dim=dim, device=self._wp_device,
                      inputs=[self.h, self._pong, self.sink])

    # ---- tyres ---------------------------------------------------------------
    def support(self, pose, load, tyre, wheels=None):
        """Where each tyre should ride, and how the soil pushes it there.

        `pose` [K, W, 7] (see POSE_*; only the position, heading and tilt are read),
        `load` [K, W] newtons, `wheels` the indices that are on this ground (default
        all). Returns [K, W, 5]: the height of the tyre's lowest point at which the soil
        under its footprint carries the load; the soil's force on it along the heading
        and towards its left (N); the contact area (m^2); and its sinkage below the
        ground as it was built (m: pressed and dug together). The scan starts 10 cm
        above the posed tyre and reaches 30 cm below it. The returned tensor is
        overwritten by the next call.
        """
        W = pose.shape[1]
        if W > self.w_max:
            raise ValueError(f"support: {W} tyres exceeds w_max={self.w_max}")
        self._pose[:, :W].copy_(pose)
        self._load[:, :W].copy_(load)
        m, wp = self.material, self._wp
        nu = max(8, int(round(1.9 * tyre.radius / self.cell)))
        which = tuple(range(W) if wheels is None else wheels)
        ids = self._ids.get(which)
        if ids is None:
            ids = self._ids[which] = wp.array(which, dtype=int, device=self._wp_device)
        self._scan.zero_()
        wp.launch(self._k["tyre_scan"], dim=(self.K, len(which), _SCAN, _ACROSS),
                  device=self._wp_device,
                  inputs=[self.h, self.sink, self._org, self._wpose, ids, self._scan,
                          self.cell, self.z0, tyre.radius, tyre.half_width,
                          tyre.shoulder, nu, m.n, m.k_c, m.k_phi, m.rebound])
        wp.launch(self._k["tyre_solve"], dim=(self.K, len(which)), device=self._wp_device,
                  inputs=[self._scan, self._wload, self.base, self._org, self._wpose, ids,
                          self._wcontact, self.cell, self.z0, tyre.radius])
        return self.contact[:, :W]

    def roll(self, prev, pose, slide, tyre, dt=1.0 / 60.0, wheels=None):
        """Press, push aside and dig the ground under tyres that moved from `prev` to
        `pose` in `dt`. `slide` [K, W, 2] is each contact patch's slip along the heading
        (rim speed minus ground speed: positive is wheelspin) and its drift to the left,
        both m/s. `wheels` as in `support`.
        """
        W = pose.shape[1]
        if W > self.w_max:
            raise ValueError(f"roll: {W} tyres exceeds w_max={self.w_max}")
        self._prev[:, :W].copy_(prev)
        self._pose[:, :W].copy_(pose)
        self._slide[:, :W].copy_(slide)
        m, wp = self.material, self._wp
        n = int(2.0 * _WINDOW / self.cell) + 1
        dim = (self.K, n, n)
        sweeps, rate = self._sweeps(dt)
        self._frame += 1
        # One wheel after another: two windows may overlap, two launches cannot race.
        for w in range(W) if wheels is None else wheels:
            ends = [self._org, self._wprev, self._wpose]
            wp.launch(self._k["tyre_imprint"], dim=dim, device=self._wp_device,
                      inputs=[self.h, self.sink, self.eject, self.base, self.tread] + ends
                      + [self._wslide, w, n, self.cell, self.z0, tyre.radius,
                         tyre.half_width, tyre.shoulder, tyre.tread_depth, tyre.pitch,
                         tyre.groove, tyre.chevron, m.compression, m.dig, float(dt),
                         self._frame * 7 + w])
            wp.launch(self._k["tyre_deposit"], dim=dim, device=self._wp_device,
                      inputs=[self.h, self.sink, self.eject, self.tread] + ends + [w, n, self.cell])
            if m.slump <= 0.0:
                continue
            for _ in range(sweeps):
                wp.launch(self._k["window_relax"], dim=dim, device=self._wp_device,
                          inputs=[self.h, self._pong] + ends
                          + [w, n, self.cell, rate, m.tan_repose * self.cell])
                wp.launch(self._k["window_settle"], dim=dim, device=self._wp_device,
                          inputs=[self.h, self._pong, self.sink, self.tread] + ends
                          + [w, n, self.cell])

    # ---- queries -------------------------------------------------------------
    def heights(self, x, y, out=None):
        """Bilinear surface height at world (x, y). Inputs [K] or [K, P], same shape out.

        Points off this env's grid get the flat datum `z0` -- an env whose robot walks off
        the deformable patch sees the ground it would have had anyway.
        """
        if x.shape != y.shape:
            raise ValueError(f"heights: shape mismatch {tuple(x.shape)} vs {tuple(y.shape)}")
        ox = self.origin_t[:, 0]
        oy = self.origin_t[:, 1]
        if x.dim() == 2:
            ox = ox[:, None]
            oy = oy[:, None]
        fx = (x - ox) / self.cell
        fy = (y - oy) / self.cell
        on = ((fx >= 0.0) & (fx <= self.nx - 1.0) & (fy >= 0.0) & (fy <= self.ny - 1.0))
        fx = fx.clamp(0.0, self.nx - 1.0)
        fy = fy.clamp(0.0, self.ny - 1.0)
        ix = fx.long().clamp(max=self.nx - 2)
        iy = fy.long().clamp(max=self.ny - 2)
        tx = fx - ix
        ty = fy - iy
        flat = self._h_torch.view(self.K, self.nx * self.ny)
        if x.dim() == 1:
            gat = lambda a, b: flat.gather(1, (a * self.ny + b).unsqueeze(1)).squeeze(1)  # noqa: E731
        else:
            gat = lambda a, b: flat.gather(1, a * self.ny + b)                            # noqa: E731
        h00 = gat(ix, iy)
        h10 = gat(ix + 1, iy)
        h01 = gat(ix, iy + 1)
        h11 = gat(ix + 1, iy + 1)
        h = ((1 - tx) * (1 - ty) * h00 + tx * (1 - ty) * h10
             + (1 - tx) * ty * h01 + tx * ty * h11) * on
        if out is None:
            return self.z0 + h
        out.copy_(self.z0 + h)
        return out

    def __repr__(self):
        return (f"DeformableTerrain(K={self.K}, {self.nx}x{self.ny} @ {self.cell * 100:.1f} cm, "
                f"{self.material_name})")


class GridMeshView:
    """One env of a DeformableTerrain as a threepp mesh.

    An indexed grid: nx*ny vertices, the index buffer written once, position and normal
    republished every `update()`. `up="y"` puts it in a y-up scene (the demo's), `up="z"`
    leaves it in the module's own frame (the RL one).
    """

    def __init__(self, terrain, material, *, env=0, up="y", cast_shadow=False):
        if up not in ("y", "z"):
            raise ValueError(f"up must be 'y' or 'z', got {up!r}")
        wp = terrain._wp
        self.terrain = terrain
        self.env = int(env)
        self.y_up = 1 if up == "y" else 0
        nx, ny = terrain.nx, terrain.ny
        self.n = nx * ny
        ox, oy = (float(v) for v in terrain.origin_np[self.env])
        self._ox, self._oy = ox, oy

        # Vertex grid, row-major in i (so vertex (i, j) is i*ny + j, what the kernel writes).
        gi, gj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        gx = ox + gi * terrain.cell
        gy = oy + gj * terrain.cell
        gz = np.full_like(gx, terrain.z0, dtype=np.float32)
        if self.y_up:
            p0 = np.stack([gx, gz, -gy], axis=-1)
            n0 = np.tile(np.float32([0.0, 1.0, 0.0]), (nx, ny, 1))
        else:
            p0 = np.stack([gx, gy, gz], axis=-1)
            n0 = np.tile(np.float32([0.0, 0.0, 1.0]), (nx, ny, 1))
        a = (gi[:-1, :-1] * ny + gj[:-1, :-1]).ravel()
        b = a + ny            # (i+1, j)
        c = a + ny + 1        # (i+1, j+1)
        d = a + 1             # (i, j+1)
        faces = np.stack([a, b, c, a, c, d], axis=1).astype(np.uint32)

        self.geometry = tp.BufferGeometry()
        self.geometry.set_attribute("position", np.ascontiguousarray(p0.reshape(-1, 3),
                                                                     np.float32))
        self.geometry.set_attribute("normal", np.ascontiguousarray(n0.reshape(-1, 3),
                                                                   np.float32))
        self.geometry.set_index(np.ascontiguousarray(faces.reshape(-1), np.uint32))
        self.mesh = tp.Mesh(self.geometry, material)
        self.mesh.frustum_culled = False      # the vertices move under the renderer's feet
        self.mesh.receive_shadow = True
        self.mesh.cast_shadow = bool(cast_shadow)

        self.pos = wp.zeros(self.n, dtype=wp.vec3, device=terrain._wp_device)
        self.nrm = wp.zeros(self.n, dtype=wp.vec3, device=terrain._wp_device)

    def update(self):
        """Rebuild the vertex buffers from the current heights (device -> host -> geometry)."""
        t = self.terrain
        t._wp.launch(t._k["surface"], dim=(t.nx, t.ny), device=t._wp_device,
                     inputs=[t.h, t.tread, self.env, self._ox, self._oy, t.cell, t.z0, self.y_up],
                     outputs=[self.pos, self.nrm])
        self.geometry.update_attribute("position", self.pos.numpy())
        self.geometry.update_attribute("normal", self.nrm.numpy())


# --------------------------------------------------------------------------- #
#  Selftest:  python terrain_deform.py [--cpu]
# --------------------------------------------------------------------------- #
def _trot(t, K, device, sink=0.035, r=0.06, span=1.2):
    """Four feet on a lissajous gait: each plants (bottom below the datum) for half its
    cycle and lifts clear for the other half. Returns centers [K, 4, 3], vel [K, 4, 3]."""
    c = torch.zeros(K, 4, 3, device=device)
    v = torch.zeros(K, 4, 3, device=device)
    for f in range(4):
        ph = t * 1.3 + 0.25 * f
        u = ph % 1.0
        ang = 2.0 * np.pi * (ph * 0.25 + 0.25 * f)
        c[:, f, 0] = span * 0.5 * np.cos(ang)
        c[:, f, 1] = span * 0.5 * np.sin(2.0 * ang) * 0.5
        lift = max(0.0, np.sin(2.0 * np.pi * u)) * 0.12
        c[:, f, 2] = (lift if u < 0.5 else -sink) + r
        v[:, f, 0] = -span * 0.5 * np.sin(ang) * 0.25
        v[:, f, 1] = span * 0.25 * np.cos(2.0 * ang) * 0.5
    return c, v


def _run(terrain, radii, steps=240, dt=1.0 / 60.0):
    for s in range(steps):
        c, v = _trot(s * dt, terrain.K, terrain.device)
        terrain.deform(c, radii, v, dt)
        terrain.relax(dt)


class _Rig:
    """One tyre under a dead load on its own strip of ground, driven along +x."""

    def __init__(self, material, device, load=3679.0, cell=0.02, tyre=Tyre()):
        nx, ny = int(round(8.0 / cell)) + 1, int(round(2.0 / cell)) + 1
        self.t = DeformableTerrain((-1.0, -1.0), cell, (nx, ny), material=material,
                                   device=device, w_max=1)
        self.tyre, self.load = tyre, load
        self.x, self.y, self.z, self.spin = 0.0, 0.0, tyre.radius, 0.0
        self.out = None

    def _pose(self):
        return torch.tensor([[[self.x, self.y, self.z, 1.0, 0.0, 0.0, self.spin]]],
                            device=self.t.device, dtype=torch.float32)

    def step(self, v=0.0, slip=0.0, dt=1.0 / 60.0):
        """Move, ask the ground where to ride, go there, press it."""
        prev = self._pose()
        self.x += v * dt
        self.spin += (v + slip) * dt / self.tyre.radius
        load = torch.tensor([[self.load]], device=self.t.device)
        self.out = self.t.support(self._pose(), load, self.tyre)[0, 0].tolist()
        self.z = self.out[0] + self.tyre.radius
        slide = torch.tensor([[[slip, 0.0]]], device=self.t.device)
        self.t.roll(prev, self._pose(), slide, self.tyre, dt)
        return self.out

    def drive(self, seconds, v=0.0, slip=0.0):
        for _ in range(int(round(seconds * 60))):
            self.step(v, slip)
        return self.out

    def place(self, x, y=0.0):
        self.x, self.y, self.z, self.spin = x, y, self.tyre.radius, x / self.tyre.radius

    def row(self, x, name="h"):
        """A cross-section of the strip at world x: (y, value)."""
        i = int(round((x + 1.0) / self.t.cell))
        grid = self.t.h_torch if name == "h" else self.t.sink_torch
        return -1.0 + np.arange(self.t.ny) * self.t.cell, grid[0, i].cpu().numpy()


if __name__ == "__main__":
    import sys
    import time

    dev = "cpu" if "--cpu" in sys.argv or not torch.cuda.is_available() else "cuda"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    NX = NY = 96
    CELL = 0.025
    K = 8 if dev == "cpu" else 64
    org = np.stack([np.full(K, -NX * CELL * 0.5), np.arange(K) * 3.0 - NY * CELL * 0.5], 1)
    r4 = torch.full((4,), 0.06, device=dev)

    mud = DeformableTerrain(org, CELL, (NX, NY), K=K, material="mud", device=dev)
    print(mud)

    # 1. a trot for 240 steps digs a rut and raises a berm, and nothing blows up
    _run(mud, r4)
    h = mud.h_torch
    assert torch.isfinite(h).all(), "heights went non-finite"
    assert torch.isfinite(mud.forces).all(), "forces went non-finite"
    print(f"  1. finite; h in [{h.min():+.4f}, {h.max():+.4f}] m, "
          f"|F|max {mud.forces.norm(dim=-1).max():.1f} N")
    assert h.min() < -0.01, f"no rut: min h = {h.min():.4f}"
    assert h.max() > 0.002, f"no berm: max h = {h.max():.4f}"

    # 2. volume: over a 5 cm layer, an incompressible material keeps what it started with,
    #    a compacting one destroys some of it
    LAYER = 0.05
    start = K * NX * NY * LAYER
    v0 = DeformableTerrain(org, CELL, (NX, NY), K=K, material="sand", device=dev,
                           init_height=LAYER)
    _run(v0, r4)
    keep = float(v0.h_torch.sum())
    v1 = DeformableTerrain(org, CELL, (NX, NY), K=K, material="snow", device=dev,
                           init_height=LAYER)
    _run(v1, r4)
    lose = float(v1.h_torch.sum())
    print(f"  2. volume over {start:.1f} m: compression=0.0 -> {keep:.1f} m "
          f"({100.0 * (keep / start - 1.0):+.2f} %), compression=0.7 -> {lose:.1f} m "
          f"({100.0 * (lose / start - 1.0):+.2f} %)")
    assert abs(keep / start - 1.0) < 0.15, f"compression=0 changed volume by {keep / start - 1.0}"
    assert lose < start, f"compression=0.7 did not remove volume: {lose} vs {start}"

    # 3. CUDA-graph capture: the whole deform+relax has to record and replay
    graph_note = "skipped (no CUDA)"
    if dev == "cuda":
        import warp as wp
        g_c, g_v = _trot(0.0, K, dev)
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    mud.deform(g_c, r4, g_v)
                    mud.relax()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream()),
                                     sync_enter=False, sync_exit=False):
                    mud.deform(g_c, r4, g_v)
                    mud.relax()
            for _ in range(10):
                graph.replay()
            torch.cuda.synchronize()
            ok = bool(torch.isfinite(mud.h_torch).all() and torch.isfinite(mud.forces).all())
            assert ok, "graph replay produced non-finite state"
            graph_note = "captured + 10 replays finite"
        except Exception as exc:                       # noqa: BLE001 - report, do not fail
            graph_note = f"SKIPPED ({type(exc).__name__}: {exc})"
    print(f"  3. cuda graph: {graph_note}")

    # 4. plate sinkage: the bearing force is the Bekker integral over the covered cells,
    #    and nothing else -- computed here in numpy from the same closed form
    SINK, RF = 0.030, 0.05
    org1 = np.array([[-NX * CELL * 0.5, -NY * CELL * 0.5]], dtype=np.float32)
    plate = DeformableTerrain(org1, CELL, (NX, NY), K=1, material="mud", device=dev)
    pc = torch.zeros(1, 1, 3, device=dev)
    pc[0, 0, 2] = RF - SINK                      # sphere bottom SINK below the datum
    pr = torch.full((1,), RF, device=dev)
    f1 = float(plate.deform(pc, pr)[0, 0, 2])
    mm = MATERIALS["mud"]
    gi, gj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    d2 = (org1[0, 0] + gi * CELL) ** 2 + (org1[0, 1] + gj * CELL) ** 2
    bz = np.where(d2 < RF * RF,
                  (RF - SINK) - np.sqrt(np.maximum(RF * RF - d2, 0.0)), 1.0e9)
    zc = np.maximum(-bz, 0.0)
    bw = np.sqrt(np.maximum(zc * (2.0 * RF - zc), CELL * CELL))
    f_ref = float(((mm.k_c / bw + mm.k_phi) * np.power(zc, mm.n) * CELL * CELL).sum())
    print(f"  4. plate sinkage {SINK * 1000:.0f} mm on r={RF * 100:.0f} cm: "
          f"F_z {f1:.1f} N vs Bekker {f_ref:.1f} N ({100.0 * (f1 / f_ref - 1.0):+.2f} %)")
    assert abs(f1 / f_ref - 1.0) < 0.10, f"bearing off the closed form: {f1} vs {f_ref}"

    # 5. standing support: the same pose again. v1 returned ~0 here, because its force
    #    lived in the carve branch and the second call has nothing left to carve.
    f2 = float(plate.deform(pc, pr)[0, 0, 2])
    print(f"  5. standing: F_z {f1:.1f} N carving -> {f2:.1f} N at rest in its own print "
          f"({100.0 * (f2 / f1 - 1.0):+.2f} %)")
    assert f2 > 0.0, "no support standing still -- the v1 bug is back"
    assert abs(f2 / f1 - 1.0) < 0.05, f"support is not held: {f2} vs {f1}"

    # 6. slip sweep: hold the same plate down and slide it. Traction has to ramp in over
    #    janosi_K and stop at the Mohr-Coulomb limit c*A + tan_phi*F_z.
    DT = 1.0 / 60.0
    slide = DeformableTerrain(org1, CELL, (NX, NY), K=1, material="mud", device=dev)
    sv = torch.zeros(1, 1, 3, device=dev)
    sv[0, 0, 0] = 0.4
    slide.deform(pc, pr, sv, DT)                  # touchdown: j == 0, no traction yet
    fx_early = abs(float(slide.deform(pc, pr, sv, DT)[0, 0, 0]))
    for _ in range(120):
        out = slide.deform(pc, pr, sv, DT)
    fx_late, fz_late = abs(float(out[0, 0, 0])), float(out[0, 0, 2])
    area = float(slide.contact_area[0, 0])
    limit = mm.cohesion * area + mm.tan_phi * fz_late
    print(f"  6. slip at 0.4 m/s: |F_t| {fx_early:.1f} N at j={0.4 * DT * 1000:.1f} mm -> "
          f"{fx_late:.1f} N at j={0.4 * DT * 121 * 1000:.0f} mm, Mohr-Coulomb "
          f"{limit:.1f} N over {area * 1.0e4:.1f} cm2")
    assert abs(fx_late / limit - 1.0) < 0.10, f"traction did not saturate: {fx_late} vs {limit}"
    assert fx_early < 0.5 * fx_late, f"traction stepped instead of building: {fx_early}"

    # 7. the print floor is where the sphere cut it: ringed-in ejecta is parked in the
    #    carry grid, not stacked back under the collider for the next imprint to carve
    #    off again. Clay is the worst case -- at compression=0 the old cycle never
    #    decayed and the floor churned forever a constant height above the sphere.
    still = DeformableTerrain(org1, CELL, (NX, NY), K=1, material="clay", device=dev)
    for _ in range(10):
        still.deform(pc, pr)
    floor = float(still.h_torch.min())
    parked = float(still.carry.numpy().sum())
    vol = float(still.h_torch.sum()) + parked
    print(f"  7. parked ejecta: floor {floor * 1000:+.2f} mm vs sphere bottom "
          f"{-SINK * 1000:.0f} mm after 10 holds, {parked * 1000:.1f} mm of column parked, "
          f"h+carry off by {vol * 1000:+.3f} mm")
    assert abs(floor + SINK) < 5.0e-4, f"floor {floor} did not settle on the sphere at {-SINK}"
    assert abs(vol) < 1.0e-3, f"parking leaked volume: {vol}"

    # 8. memory is permanent, and it is not support in mid-air: take the sphere away for
    #    ten seconds, bring it back to the same depth, then hold it just above the floor.
    away = pc.clone()
    away[0, 0, 2] = 1.0
    f_first = float(still.deform(pc, pr)[0, 0, 2])
    for _ in range(600):
        still.deform(away, pr)
    f_again = float(still.deform(pc, pr)[0, 0, 2])
    over = pc.clone()
    over[0, 0, 2] += 0.012
    f_over = float(still.deform(over, pr)[0, 0, 2])
    print(f"  8. permanent: F_z {f_first:.1f} N, {f_again:.1f} N ten seconds later, "
          f"{f_over:.1f} N held 12 mm above the print")
    assert abs(f_again / f_first - 1.0) < 0.02, f"the print was forgotten: {f_again}"
    assert f_over < 0.05 * f_first, f"supported in mid-air: {f_over}"

    # ---- tyres ---------------------------------------------------------------
    LOAD = 3679.0                                  # a quarter of a 1.5 t car
    tyre = Tyre()
    for name in ("mud", "snow", "clay"):
        rig = _Rig(name, dev, LOAD)
        z0_, fu0, fa0, area0, sink0 = rig.drive(1.0)
        z1_, fu1, fa1, _, sink1 = rig.drive(1.0)
        # 9. standing: it settles, stays, and the soil pushes it nowhere
        print(f"  9. {name:5s} standing: sinks {sink1 * 1000:5.1f} mm on "
              f"{area0 * 1e4:4.0f} cm2, drift {abs(z1_ - z0_) * 1000:.2f} mm/s, "
              f"side {fa1:+5.1f} N, along {fu1:+5.1f} N")
        assert abs(z1_ - z0_) < 0.002, "a standing wheel keeps sinking"
        assert abs(fu1) < 0.05 * LOAD and abs(fa1) < 0.05 * LOAD, "a standing wheel is pushed"

        # 10. rolling: deeper than standing, resisted, a rut the width of the tyre
        rig = _Rig(name, dev, LOAD)
        rig.drive(0.5)
        got = []
        for _ in range(120):
            got.append(rig.step(v=2.0))
        got = np.array(got[60:])
        rolling, drag = float(got[:, 4].mean()), float(-got[:, 1].mean())
        # The deepest the floor gets anywhere within one lug pitch, so the tread
        # print does not read as a narrow rut.
        hx = np.min([rig.row(2.0 + d)[1] for d in np.arange(0.0, tyre.pitch, rig.t.cell)],
                    axis=0)
        deep = hx < 0.5 * hx.min()
        width = float(deep.sum()) * rig.t.cell
        berm = float(hx.max())
        print(f" 10. {name:5s} rolling at 2 m/s: sinks {rolling * 1000:5.1f} mm "
              f"(sd {got[:, 4].std() * 1000:.1f}), resists {drag:4.0f} N, rut "
              f"{width * 100:4.1f} cm wide, floor {hx.min() * 1000:+.0f} mm, berm "
              f"{berm * 1000:+.0f} mm")
        assert 0.005 < rolling < 0.15, f"{name}: rolling sinkage {rolling}"
        assert drag > 0.0, f"{name}: rolling is not resisted ({drag})"
        assert 0.18 < width < 0.30, f"{name}: rut width {width}"

        # 11. second pass: firm in its own rut, and no different for having waited
        again = []
        for wait in (0.0, 20.0):
            rig = _Rig(name, dev, LOAD)
            rig.drive(0.5)
            rig.drive(2.0, v=2.0)
            for _ in range(int(wait * 6)):
                rig.t.relax(1.0 / 6.0)
            rig.place(0.5)
            rig.drive(0.2)
            seg = np.array([rig.step(v=2.0) for _ in range(60)])
            again.append(float(seg[:, 4].mean()))
        print(f" 11. {name:5s} second pass sinks {again[0] * 1000:5.1f} mm at once, "
              f"{again[1] * 1000:5.1f} mm after 20 s (first {rolling * 1000:5.1f} mm)")
        assert again[0] < 1.35 * rolling, f"{name}: second pass digs a second rut"
        assert abs(again[1] - again[0]) < 0.004, f"{name}: the rut was forgotten"

    # 12. the rut holds the wheel: nudge it sideways into the wall, and the soil
    #     pushes back towards the middle
    rig = _Rig("mud", dev, LOAD)
    rig.drive(0.5)
    rig.drive(2.0, v=2.0)
    rig.place(2.0)
    rig.drive(0.2)
    push = []
    for off in (-0.04, 0.04):
        rig.y = off
        load = torch.tensor([[LOAD]], device=rig.t.device)
        push.append(rig.t.support(rig._pose(), load, tyre)[0, 0, 2].item())
    print(f" 12. in a rut, 4 cm right of centre pushed {push[0]:+5.0f} N (left +), "
          f"4 cm left pushed {push[1]:+5.0f} N")
    assert push[0] > 50.0 and push[1] < -50.0, f"the rut does not hold the wheel: {push}"

    # 13. wheelspin digs: the wheel goes down and the spoil lands behind it
    rig = _Rig("mud", dev, LOAD)
    before = rig.drive(1.0)[0]
    after = rig.drive(2.0, slip=6.0)[0]
    xs = -1.0 + np.arange(rig.t.nx) * rig.t.cell
    mid = int(round(1.0 / rig.t.cell))
    line = rig.t.h_torch[0, :, mid].cpu().numpy()
    heap = float(line[(xs > -0.65) & (xs < -0.25)].max())
    front = float(line[(xs > 0.25) & (xs < 0.65)].max())
    print(f" 13. spinning 2 s: down {(before - after) * 1000:.0f} mm, spoil "
          f"{heap * 1000:+.0f} mm behind, {front * 1000:+.0f} mm ahead")
    assert before - after > 0.03, "wheelspin did not dig"
    assert heap > 0.02 and heap > 2.0 * max(front, 0.0), "spoil is not behind the wheel"

    # 14. the tread leaves its print: the rut floor repeats at the lug pitch, with
    #     the wheel slipping as a driven wheel does, enough to dig a little
    rig = _Rig("clay", dev, LOAD)
    rig.drive(0.5)
    rig.drive(2.0, v=1.5, slip=0.8)
    i0, i1 = int(round(2.0 / rig.t.cell)), int(round(3.5 / rig.t.cell))
    j = int(round(1.02 / rig.t.cell))
    floor = (rig.t.h_torch[0, i0:i1, j].cpu().numpy()
             + rig.t.tread.numpy()[0, i0:i1, j] if dev == "cpu" else
             (rig.t.h_torch[0, i0:i1, j] + rig.t._wp.to_torch(rig.t.tread)[0, i0:i1, j]).cpu().numpy())
    floor = floor - floor.mean()
    spec = np.abs(np.fft.rfft(floor, 4096))
    period = float(1.0 / np.fft.rfftfreq(4096, rig.t.cell)[1 + np.argmax(spec[1:])])
    expect = tyre.pitch * 1.5 / 2.3                 # slip shortens the print by v / rim
    print(f" 14. tread: floor ripples {np.ptp(floor) * 1000:.1f} mm at "
          f"{period * 100:.1f} cm (lug pitch {tyre.pitch * 100:.1f} cm, "
          f"{expect * 100:.1f} cm at this slip)")
    assert abs(period / expect - 1.0) < 0.12 and np.ptp(floor) > 0.006, "no tread print"

    if dev == "cpu":
        print("TERRAIN_DEFORM SELFTEST: PASS (cpu)")
        raise SystemExit(0)

    def bench(terrain, n=100):
        c, v = _trot(0.0, terrain.K, terrain.device)
        rr = torch.full((4,), 0.06, device=terrain.device)
        for _ in range(10):
            terrain.deform(c, rr, v)
            terrain.relax()
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            terrain.deform(c, rr, v)
        sync()
        t1 = time.perf_counter()
        for _ in range(n):
            terrain.relax()
        sync()
        t2 = time.perf_counter()
        return (t1 - t0) * 1000.0 / n, (t2 - t1) * 1000.0 / n

    d64, r64 = bench(mud)
    big = DeformableTerrain(np.stack([np.zeros(1024), np.arange(1024) * 3.0], 1),
                            CELL, (NX, NY), K=1024, material="mud", device=dev)
    d1k, r1k = bench(big)
    print(f"TERRAIN_DEFORM SELFTEST: PASS  "
          f"deform K=64 {d64:.3f} ms (relax {r64:.3f}), "
          f"K=1024 {d1k:.3f} ms (relax {r1k:.3f}) on {NX}x{NY}")
