"""How she goes: the sea under each of her stations lifts, pitches and rolls her, and where she and the water meet hard
she throws spray and foam.

Her planking is cut into stations, and the water's height is read at each one on both sides (Ocean.sample_heights). The
buoyancy of the part of each half section under water, at its own lever, moves her in heave, pitch and roll. She sails
through the water, and the water goes to and fro with the waves and takes her along: up with the crest and down into the
trough after it, toward the next one (Ocean.sample_displacements). So the foam about her goes by at her own speed. A crest that breaks against her side does not carry her:
it comes at the speed of the wave, strikes (strike()), shoves her bodily to leeward, leans her over and knocks her head
about, and what it loses to her stands up against her planking and is thrown back. The same water says how fast it and the
planking close on each other, and that is the throw; where she has been, the water is white and stirred (trail()).
"""
import math

import numpy as np

import threepp as tp

import hull

G, RHO = 9.81, 1025.0
HALF_LENGTH, HALF_BEAM = 10.5, 2.10       # m: her plan at the waterline, sharp at both ends
REACH = 3.0                               # m: how far off her side a crest is looked for
SURF = 6.5                                # m/s: how fast the broken top of one comes
PILE = 0.5                                # how much of its head the water that meets her side keeps (they lie close: 0.7 of it in all)


class Voyage:
    def __init__(self, ocean, heading, speed, wind_toward, wind_speed, heel=math.radians(9.0)):
        self.ocean, self.heading, self.speed0 = ocean, heading, speed
        self.wind = wind_speed * np.array([math.cos(wind_toward), 0.0, math.sin(wind_toward)])
        self.heel0 = heel
        self.z = np.linspace(-10.4, 10.4, 25)
        self.dz = self.z[1] - self.z[0]
        # Each half section: its breadth at every height, the area under that height and that area's lever.
        self.ys = np.linspace(-1.0, 2.4, 120)
        dy = self.ys[1] - self.ys[0]
        self.b = np.array([[hull.at_height(y, z, inside=0.0) if y > -0.95 else 0.0 for y in self.ys] for z in self.z])
        for i, z in enumerate(self.z):                        # above her rail the planking ends: hold its breadth
            v = np.linspace(0.02, 1, 80)
            e = hull._curve(hull.STEM, v)[:, 0]
            top = hull.surface(1.0, np.clip(z / e[-1], -0.999, 0.999))[1]
            low = hull.surface(v, np.clip(z / e, -0.999, 0.999))[:, 1].min()
            self.b[i, self.ys < low] = 0.0
            k = np.searchsorted(self.ys, top) - 1
            self.b[i, k:] = self.b[i, k]
        self.area = np.cumsum(self.b, 1) * dy
        self.lever = np.cumsum(0.5 * self.b ** 2, 1) * dy
        i0 = np.searchsorted(self.ys, 0.0)
        self.mass = float(2 * RHO * self.area[:, i0].sum() * self.dz)
        self.half = np.maximum(self.b[:, i0] * 0.55, 0.12)
        # What a wave presses on her with dies away under the surface, the shorter the wave the sooner (Smith, 1883): a
        # hull does not feel the chop, only the sea under some metres of her at a time.
        soft = np.exp(-0.5 * ((self.z[:, None] - self.z[None]) / 2.4) ** 2)
        self.soft = soft / soft.sum(0, keepdims=True)
        self.I_pitch = self.mass * 5.4 ** 2                    # (the water she carries along comes on top, step())
        self.floats = float(2 * self.area[:, i0].sum())
        self.I_roll = 1.35 * self.mass * 1.75 ** 2
        # What it takes to lean her over, per radian: how far the sail does it is given (heel).
        lean = [sum(RHO * G * self.dz * np.interp(-a * e * self.half[k], self.ys, self.lever[k]) * e for k in range(len(self.z)) for e in (1, -1)) for a in (0.0, 0.1)]
        self.k_roll = float(lean[0] - lean[1]) / 0.1
        self.trim = float(2 * RHO * G * (self.area[:, i0] * self.z).sum() * self.dz)
        self.pos, self.vel = np.array([0.0, 0.0, 0.0]), np.zeros(3)
        self.yaw, self.yaw_rate = math.pi / 2 - heading, 0.0
        self.pitch = self.roll = self.pitch_rate = self.roll_rate = 0.0
        self.roll = heel
        self.shove, self.blow = 0.0, 0.0
        # Where she would be on a flat sea, which is where she is in the water; how far the waves have it from there now;
        # and how far round they have turned her.
        self.rest, self.carried, self.turned = np.zeros(2), np.zeros(2), 0.0
        self.far, self.through = np.zeros((len(self.z), 2)), np.zeros(3)
        self.speed, self.t = speed, 0.0
        self.h_was = None
        # What the planking meets: points along both bows and sides, the waterline's, and her waves' footprint.
        self.throw_z = np.concatenate([np.linspace(11.2, 5.0, 12), np.linspace(4.0, -7.0, 10)])
        self.level = np.zeros((2, len(self.throw_z)))
        self.was = None
        self.hit = np.zeros((2, len(self.throw_z)))
        self.close, self.pile = np.zeros((2, len(self.throw_z))), []
        self.rng = np.random.default_rng(1030)

    # ── her frame ───────────────────────────────────────────────────────────
    def basis(self):
        """Her axes in the world as columns: x to port, y up, z ahead."""
        cy, sy, cp, sp, cr, sr = (f(a) for a in (self.yaw, self.pitch, self.roll) for f in (math.cos, math.sin))
        z = np.array([sy * cp, sp, cy * cp])
        x0 = np.array([cy, 0.0, -sy])
        y0 = np.cross(z, x0)
        x = cr * x0 + sr * y0
        return np.stack([x, np.cross(z, x), z], 1)

    def world(self, p):
        return self.pos + np.asarray(p, float) @ self.basis().T

    def sea(self, x, z):
        return np.asarray(self.ocean.sample_heights(x.astype(np.float32).ravel(), z.astype(np.float32).ravel())).reshape(x.shape).astype(float)

    # ── one step ────────────────────────────────────────────────────────────
    def step(self, dt):
        self.t += dt
        f = np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)])
        p = np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])
        side = np.array([1.0, -1.0])[:, None]
        X = self.pos[0] + f[0] * self.z[None] + p[0] * side * self.half[None]
        Z = self.pos[2] + f[2] * self.z[None] + p[2] * side * self.half[None]
        raw = self.sea(X, Z)
        struck = self.strike(raw, X + p[0] * side * REACH, Z + p[2] * side * REACH, p)
        h = raw @ self.soft
        h = h.mean(0) + 0.75 * (h - h.mean(0))
        if self.h_was is None:
            self.h_was = h
            self.pos[1] = float(h.mean())
        rise = np.clip((h - self.h_was) / max(dt, 1e-4), -8, 8)
        self.h_was = h
        # The blow at each station (N, to port): water at the crest's own speed against a metre of her side.
        into = np.maximum(SURF * struck + side * self.shove, 0.0)      # (she gives way: what is left of it)
        force = -(side * 0.5 * RHO * 1.1 * 0.95 * self.dz * struck * into ** 2).sum(0)
        self.blow = float(np.abs(force).sum())
        n = 3
        s = dt / n
        for _ in range(n):
            # The water's height up her own side, port and starboard, at each station.
            at = self.pos[1] + self.pitch * self.z[None] + self.roll * side * self.half[None]
            y = h - at
            k = np.clip((y - self.ys[0]) / (self.ys[1] - self.ys[0]), 0, len(self.ys) - 1.001)
            i = k.astype(int)
            w = k - i
            r = np.arange(len(self.z))[None].repeat(2, 0)
            A = self.area[r, i] * (1 - w) + self.area[r, i + 1] * w
            L = self.lever[r, i] * (1 - w) + self.lever[r, i + 1] * w
            F = RHO * G * A * self.dz
            lift = rise * 0.45                                  # (the water under her keel hardly rises; the waves she makes herself hold her)
            own = self.vel[1] + self.pitch_rate * self.z[None] + self.roll_rate * side * self.half[None]
            b = self.b[r, np.searchsorted(self.ys, 0.0)]
            D = 4300.0 * b * (lift - own) * self.dz * np.clip(A / 0.9, 0.35, 1)
            # The water about her goes with her, three quarters of her own mass again, and less of it over the back of a
            # crest; but she is heavy and low, and some of her keel is always in it: she is never thrown clear.
            wet = min(max(float(A.sum()) / self.floats, 0.5), 1.0)
            acc = (F.sum() + D.sum() - self.mass * G) / ((1 + 0.75 * wet) * self.mass)
            self.vel[1] += acc * s
            self.pitch_rate += ((F * self.z).sum() - self.trim + (D * self.z).sum()) / ((1 + 0.9 * wet) * self.I_pitch) * s
            M = RHO * G * self.dz * (L * side).sum() + (D * side * self.half).sum()
            gust = 1 + 0.16 * math.sin(0.43 * self.t) + 0.09 * math.sin(1.07 * self.t + 2)
            M += self.k_roll * self.heel0 * gust * math.cos(self.roll)
            M -= 0.75 * float(force.sum())                       # the blow lands high on her side, over her weight's middle
            # (her sail is a paddle that size at the top of a pole: she cannot swing fast)
            self.roll_rate += (M / self.I_roll - 1.9 * self.roll_rate) * s
            self.pos[1] += self.vel[1] * s
            self.pitch = float(np.clip(self.pitch + self.pitch_rate * s, -0.5, 0.5))
            self.roll = float(np.clip(self.roll + self.roll_rate * s, -0.55, 0.55))
        # She loses way uphill and gains it down; a crest carries her along with it and a trough brings her back, and where
        # her bow is in the one and her stern in the other they turn her, until the helmsman has her again.
        self.speed += ((self.speed0 - self.speed) * 0.30 - 4.2 * self.pitch) * dt
        self.speed = float(np.clip(self.speed, 0.5 * self.speed0, 1.6 * self.speed0))
        self.shove += float(force.sum()) / (1.8 * self.mass) * dt
        self.shove *= math.exp(-dt * (0.45 + 0.5 * abs(self.shove)))      # her keel and her side in the water stop her again
        # Her way through the water, with a little leeway; and the water's own, the mean along her (a short wave under a part
        # of her does not move her), with what it has her bow and her stern apart turning her.
        go, across = f[[0, 2]], p[[0, 2]]
        self.through[[0, 2]] = go * self.speed + across * (self.shove - 0.35)
        self.rest += self.through[[0, 2]] * dt
        at = self.rest[None] + self.z[:, None] * go[None]
        far = self.ocean.sample_displacements(at[:, 0].astype(np.float32), at[:, 1].astype(np.float32), 0b011)[:, [0, 2]].astype(float)
        self.far = far
        k = 1 - math.exp(-dt / 0.12)
        self.carried += (far.mean(0) - self.carried) * (k if self.t > 0.5 else 1.0)
        was = self.turned
        self.turned += (0.8 * math.atan2(float((far[-7:].mean(0) - far[:7].mean(0)) @ across), 15.6) - self.turned) * k
        self.yaw_rate += 0.55 * float((force * self.z).sum()) / (1.8 * self.mass * 36.0) * dt
        self.yaw_rate += (-0.9 * self.yaw_rate + (math.pi / 2 - self.heading - self.yaw) * 0.30) * dt      # the helmsman
        self.yaw += self.yaw_rate * dt + self.turned - was
        old = self.pos[[0, 2]].copy()
        self.pos[[0, 2]] = self.rest + self.carried
        self.vel[[0, 2]] += ((self.pos[[0, 2]] - old) / max(dt, 1e-4) - self.vel[[0, 2]]) * (1 - math.exp(-dt / 0.05))

    def strike(self, at_side, x, z, p):
        """How hard the sea breaks against her at each place, 0 .. 1: where it stands steep on her weather side, a few
        metres off, and comes on."""
        face = (self.sea(x, z) - at_side) / REACH
        wd = self.wind / np.linalg.norm(self.wind)
        toward = np.clip(-np.array([1.0, -1.0]) * float(wd @ p), 0, 1)[:, None]
        k = np.clip((face - 0.075) / 0.26, 0, 1)
        return k * k * (3 - 2 * k) * toward

    def place(self, group, exclusion):
        from ship import quaternion
        group.position.set(*map(float, self.pos))
        group.quaternion.set(*quaternion(self.basis()))
        e = exclusion
        c = self.world([0, 0, 0])
        e.center_x, e.center_z, e.center_y = float(c[0]), float(c[2]), float(c[1])
        e.half_length, e.half_beam, e.stern_beam, e.bow_power = HALF_LENGTH, HALF_BEAM, 0.0, 1.0
        e.open, e.flare, e.freeboard = True, 0.78, 1.10
        e.sin_yaw, e.cos_yaw = math.sin(self.yaw), math.cos(self.yaw)
        e.pitch, e.roll = float(self.pitch), float(self.roll)

    def on_water(self, P):
        """Which water lies at the places P (..., 3) about her: its own rest point, where what is laid on it belongs
        (Ocean's wake field, as its foam, goes with the water). Off with what she has pushed it aside, off with the waves."""
        go, across = np.array([math.sin(self.yaw), math.cos(self.yaw)]), np.array([math.cos(self.yaw), -math.sin(self.yaw)])
        d = np.asarray(P, float)[..., [0, 2]] - self.pos[[0, 2]]
        x, z = d @ across, d @ go
        b = HALF_BEAM * np.clip(1 - (z / HALF_LENGTH) ** 2, 0, 1)
        x = np.sign(x) * np.sqrt(np.maximum(x * x - b * b, 0.0))
        far = np.stack([np.interp(z, self.z, self.far[:, i]) for i in (0, 1)], -1)
        q = self.pos[[0, 2]] + x[..., None] * across + z[..., None] * go - far
        return np.stack([q[..., 0], np.zeros_like(x), q[..., 1]], -1)

    def course(self):
        """Where a companion of hers would be (a camera, a bird): level with the sea and going her way, without what the
        waves do to her. So she is seen to move, and not the world round her."""
        return np.array([self.rest[0], 0.0, self.rest[1]])

    def wind_in_ship(self):
        return (self.wind - self.vel) @ self.basis()

    # ── what she throws ─────────────────────────────────────────────────────
    def throw(self, dt, rate=1.0):
        """Rows for Spray.set_sources, and the foam she lays: where planking and water close hard."""
        R = self.basis()
        zs = self.throw_z
        near = np.array([hull.at_height(0.35, z, inside=-0.10) for z in zs]) if not hasattr(self, "_near") else self._near
        self._near = near
        side = np.array([1.0, -1.0])[:, None]
        guess = np.stack([np.broadcast_to(side * (near + 0.25), (2, len(zs))), np.zeros((2, len(zs))), np.broadcast_to(zs, (2, len(zs)))], -1)
        W = self.world(guess)
        h = self.sea(W[..., 0], W[..., 2])
        if self.was is None or dt <= 0:
            self.was = dict(h=h, P=None)
            return np.zeros((0, 26), np.float32), []
        rise = np.clip((h - self.was["h"]) / dt, -9, 9)          # at a point that goes along with her
        across = R[:, 0] / max(math.hypot(R[0, 0], R[2, 0]), 1e-6)
        struck = self.strike(h, W[..., 0] + across[0] * side * REACH, W[..., 2] + across[2] * side * REACH, across)
        # Where the water stands on her planking: its height in her own frame, and the surface there.
        y = np.clip(((h - W[..., 1]) / max(R[1, 1], 0.5)), -0.9, 2.2)
        wl = zs[None].repeat(2, 0)
        stem = hull._curve(hull.STEM, np.linspace(0, 1, 60))
        zmax = np.interp(y, stem[:, 1], stem[:, 0]) - 0.05
        z_in = np.minimum(wl, zmax)
        v = self._girth(y, z_in)
        e = np.interp(v, np.linspace(0, 1, 60), stem[:, 0])
        u = np.clip(z_in / e, -0.995, 0.995)
        S, N = hull.surface(v, u), hull.normal(v, u)
        up = hull.surface(np.minimum(v + 0.04, 1.0), u) - hull.surface(np.maximum(v - 0.04, 0.0), u)
        up /= np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-6)
        flip = np.stack([side * np.ones((2, len(zs))), np.ones((2, len(zs))), np.ones((2, len(zs)))], -1)
        S, N, up = S * flip, N * flip, up * flip
        P = self.pos + S @ R.T
        n, t = N @ R.T, up @ R.T
        om = R @ np.array([-self.pitch_rate, 0.0, self.roll_rate])
        own = np.array([self.vel[0], self.vel[1], self.vel[2]]) + np.cross(om, P - self.pos)
        # The water's own way: up and down as read, along with the waves by their height (deep water: omega eta).
        wd = self.wind / np.linalg.norm(self.wind)
        eta, f2 = h - h.mean(), np.array([math.sin(self.yaw), math.cos(self.yaw)])
        water = np.zeros_like(P)
        water[..., 1] = rise
        water[..., [0, 2]] = self.vel[[0, 2]] - f2 * self.speed      # (the long waves take her and it alike)
        water += (0.35 * eta)[..., None] * wd
        water += (SURF * struck)[..., None] * wd                 # a breaker comes at its wave's speed, not its water's
        rel = own - water
        c = (rel * n).sum(-1)                                    # how fast they close
        c = np.where(y > 1.95, 0.35 * c, c)                      # over the rail there is no planking to throw it
        hard = 0.95 * np.tanh(np.clip((c - 0.9) / 3.5, 0, None) ** 1.6 / 0.95)     # (a sheet is only so thick)
        self.hit = np.maximum(self.hit * math.exp(-dt / 0.16), hard)   # a sheet goes on leaving for a moment
        bow = np.clip((zs - 2.0) / 7.0, 0, 1)[None]
        a = self.hit * (0.75 + 0.55 * bow)
        # What closes on her stands up against her side as high as its speed would carry it, and what draws away from her
        # leaves a hollow: as a pressure on the water there (VesselWash.put's push, N), which runs off from her as waves.
        self.close = np.clip(c, -4, 6)
        # (no higher than a metre, and not at all where it stands at her rail already: the rest of it is spray)
        meets = np.clip(c, -3.0, 4.2)
        stand = np.sign(meets) * meets ** 2 / (2 * G) * np.where(meets > 0, np.clip((1.25 - y) / 0.8, 0, 1), 1.0)
        heap = self.on_water(P + n * 0.6)
        self.pile = [(f"pile{s}{i}", heap[s, i], 0.95, -PILE * RHO * G * math.pi * 0.95 ** 2 * float(stand[s, i:i + 2].mean()))
                     for s in range(2) for i in range(0, len(zs), 2)]
        # The throw: up the planking and out, faster than they closed, carrying her way.
        jet = (1.6 + 7.6 * np.tanh(np.clip(c, 0, None) / 4.2))[..., None] * (0.95 * t + 0.62 * n + np.array([0, 0.30, 0]))
        V = 0.80 * own * np.array([1, 0.5, 1]) + jet
        lift = P + n * 0.06 + np.array([0, 0.10, 0])
        if self.was["P"] is None:
            self.was.update(P=lift, V=V)
        rows = []
        for s in range(2):
            for i in range(len(zs) - 1):
                g = 0.5 * (a[s, i] + a[s, i + 1])
                long_ = float(np.linalg.norm(lift[s, i] - lift[s, i + 1]))
                if g < 0.012 or long_ > 2.5:
                    continue
                q = 50000.0 * rate * g * long_
                rows.append([*lift[s, i], *lift[s, i + 1], *self.was["P"][s, i], *self.was["P"][s, i + 1], *V[s, i], *V[s, i + 1],
                             q, 0.00095, 0.07, 0.13, 1.0, 0.13 + 0.16 * g, 1.3 + 0.4 * min(g, 1.0), 1.0])
        there, way = self.on_water(P + n * 0.3), own - self.vel + self.through
        foam = [(f"{s}{i}", there[s, i], way[s, i] * 0.25 + n[s, i] * 1.4, float(self.hit[s, i])) for s in range(2) for i in range(len(zs)) if self.hit[s, i] > 0.05]
        self.was = dict(h=h, P=lift, V=V)
        return np.array(rows, np.float32).reshape(-1, 26), foam

    # ── what she leaves ─────────────────────────────────────────────────────
    def trail(self):
        """The water she has stirred: rows of (name, place, the way it goes, radius, foam, air, stir)."""
        R, out = self.basis(), []
        f, p = R[:, 2], R[:, 0]
        go = self.speed / self.speed0
        near = lambda z: float(np.interp(z, self.throw_z[::-1], self._near[::-1])) if abs(z) < 11 else 0.0
        rough = lambda k, r: 0.62 + 0.38 * math.sin(r * self.t + 1.9 * k) * math.sin(0.63 * r * self.t + 2.7 * k + 1)
        wet = np.interp(self.throw_z, self.z, (self.h_was.mean(0) - self.pos[1] - self.pitch * self.z))
        # Along both bows her planking turns the water over, and it runs aft beside her.
        for k, (z, out_, r, white) in enumerate(((10.2, 1.7, 0.30, 0.70), (8.6, 1.5, 0.36, 0.72), (6.6, 1.1, 0.40, 0.52), (3.5, 0.7, 0.42, 0.34), (0.0, 0.5, 0.45, 0.28), (-3.5, 0.4, 0.50, 0.28), (-7.0, 0.2, 0.55, 0.36))):
            for side in (1, -1):
                under = float(np.clip((np.interp(z, self.throw_z[::-1], wet[::-1]) + 0.55) / 0.5, 0, 1))
                a = under * go * rough(k + 4 * side, 2.3) * (1.15 if side < 0 else 0.9)      # (more to leeward, where she leans)
                a *= 0.75 + 0.55 * math.tanh(0.5 * abs(float(np.interp(z, self.throw_z[::-1], self.close[0 if side > 0 else 1][::-1]))))
                q = self.world([side * (near(z) + 0.5 * r + 0.10), 0.0, z])
                out.append((f"side{k}{side}", self.on_water(q), p * side * out_ * go + 0.18 * self.through, r, white * a, 0.40 * a, 0.9 * a))
        # Astern the two sides close over the hollow she leaves, with her keel's and her steering oar's eddies in it.
        for k, (x, z, r, white, stir) in enumerate(((0.0, -10.9, 0.85, 0.80, 1.5), (0.75, -10.2, 0.55, 0.60, 1.1), (-0.75, -10.2, 0.55, 0.62, 1.1), (-1.55, -8.9, 0.38, 0.55, 1.2))):
            a = go * rough(k + 11, 1.7)
            out.append((f"stern{k}", self.on_water(self.world([x, 0.0, z])), 0.30 * self.through - p * x * 0.5, r, white * a, 0.55 * a, stir * a))
        return out

    def _girth(self, y, z):
        """v on the planking where its height is y at length z (a table, read both ways)."""
        if not hasattr(self, "_gt"):
            self._gz = np.linspace(-11.6, 11.6, 117)
            self._gy = np.linspace(-0.95, 2.4, 80)
            v = np.linspace(0.0, 1.0, 120)
            e = hull._curve(hull.STEM, v)[:, 0]
            self._gt = np.empty((len(self._gz), len(self._gy)))
            for i, zz in enumerate(self._gz):
                s = hull.surface(v, np.clip(zz / e, -0.999, 0.999))[:, 1]
                ok = np.abs(zz) < e - 1e-3
                lo = np.argmax(ok) if ok.any() else len(v) - 1
                self._gt[i] = np.interp(self._gy, np.maximum.accumulate(s[lo:]), v[lo:])
        fz = np.clip((z - self._gz[0]) / (self._gz[1] - self._gz[0]), 0, len(self._gz) - 1.001)
        fy = np.clip((y - self._gy[0]) / (self._gy[1] - self._gy[0]), 0, len(self._gy) - 1.001)
        i, j = fz.astype(int), fy.astype(int)
        a, b = fz - i, fy - j
        T = self._gt
        return (T[i, j] * (1 - a) + T[i + 1, j] * a) * (1 - b) + (T[i, j + 1] * (1 - a) + T[i + 1, j + 1] * a) * b
