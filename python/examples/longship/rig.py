"""Yard, sail and lines: what the wind moves, in the ship's frame, stepped with her."""
import math

import numpy as np

import threepp as tp

import hull
import paint
from meshkit import Kit, unit

HEAD, FOOT, DEEP = 4.75, 5.22, 6.36         # half the sail's head and foot, and its height with one reef in (m)
NU, NV = 49, 30
YARD_Y = 7.75


def _line(a, b, sag=0.0, n=20):
    t = np.linspace(0, 1, n)[:, None]
    return a + (b - a) * t - np.array([0, 1.0, 0]) * (4 * sag * t * (1 - t))


class Lines:
    """Every moving rope as one mesh: centre lines in, tubes out."""

    def __init__(self, ropes, material, sides=7):
        self.n, self.k = [len(p) for p, _ in ropes], sides
        a = np.linspace(0, 2 * np.pi, sides + 1)
        self.cs = np.stack([np.cos(a), np.sin(a)], 1)
        idx, base = [], 0
        for n in self.n:
            q = np.arange(n * (sides + 1)).reshape(n, sides + 1) + base
            a0, b0, c0, d0 = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
            idx += [np.stack([a0, c0, b0], 1), np.stack([a0, d0, c0], 1)]
            base += n * (sides + 1)
        self.n = np.array(self.n)
        (P, N), UV = self._tubes(ropes), self._uvs(ropes)
        self.geometry = tp.BufferGeometry()
        self.geometry.set_attribute("position", P)
        self.geometry.set_attribute("normal", N)
        self.geometry.set_attribute("uv", UV)
        self.geometry.set_attribute("color", np.ones_like(P))
        self.geometry.set_index(np.concatenate(idx).astype(np.uint32).reshape(-1))
        self.mesh = tp.Mesh(self.geometry, material)
        self.mesh.cast_shadow = True
        self.mesh.frustum_culled = False

    def _tubes(self, ropes):
        P = np.concatenate([p for p, _ in ropes])
        r = np.repeat([r for _, r in ropes], self.n)[:, None, None]
        ends = np.cumsum(self.n)
        first, last = ends - self.n, ends - 1
        step = np.empty_like(P)
        step[1:-1] = P[2:] - P[:-2]
        step[first], step[last] = P[first + 1] - P[first], P[last] - P[last - 1]
        t = unit(step)
        s = unit(np.stack([t[:, 1] * 0.93 - t[:, 2] * 0.20, t[:, 2] * 0.31 - t[:, 0] * 0.93, t[:, 0] * 0.20 - t[:, 1] * 0.31], 1))
        u = np.stack([s[:, 1] * t[:, 2] - s[:, 2] * t[:, 1], s[:, 2] * t[:, 0] - s[:, 0] * t[:, 2], s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]], 1)
        d = self.cs[None, :, :1] * s[:, None] + self.cs[None, :, 1:] * u[:, None]
        return (P[:, None] + d * r).reshape(-1, 3).astype(np.float32), d.reshape(-1, 3).astype(np.float32)

    def _uvs(self, ropes):
        out = []
        for p, r in ropes:
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) / 0.1
            girth = np.linspace(0, 1, self.k + 1) * max(1, round(2 * np.pi * r / 0.1))
            out.append(np.stack(np.broadcast_arrays(girth[None], along[:, None]), -1).reshape(-1, 2))
        return np.concatenate(out).astype(np.float32)

    def update(self, ropes):
        P, N = self._tubes(ropes)
        self.geometry.update_attribute("position", P)
        self.geometry.update_attribute("normal", N)


class Rig:
    def __init__(self, ship, mats, brace=math.radians(53)):
        self.group = ship
        self.brace, self.swing, self.t, self._rails = brace, 0.0, 0.0, {}
        # How hard she is pressed, 1 in the mean of the gale: as it is, and as the sheet and the yard have it, each a weight
        # on ropes that stretch, with its own time to give and to come back.
        self.load, self.sheet, self.turn = 1.0, [1.0, 0.0], [1.0, 0.0]
        # The yard, its middle at the group's origin, along x.
        kit = Kit()
        x = np.linspace(-5.3, 5.3, 60)
        kit.tube("spar", np.stack([x, 0.10 * (1 - (x / 5.3) ** 2) - 0.05, 0 * x], 1), 0.045 + 0.062 * (1 - (np.abs(x) / 5.3) ** 1.8), 16, 1.6, up=(0, 0, 1))
        for k in range(19):                                  # the sail's lashings round it
            c = -4.6 + 9.2 * k / 18
            th = np.linspace(0, 2 * np.pi, 15)
            r = 0.045 + 0.062 * (1 - (abs(c) / 5.3) ** 1.8) + 0.010
            kit.tube("rope", np.stack([np.full(15, c) + 0.03 * np.sin(th), r * np.cos(th) - 0.02, r * np.sin(th)], 1), 0.009, 5, 0.1, caps=False)
        for s in np.linspace(-0.12, 0.12, 5):                # the parrel that holds it to the mast
            th = np.linspace(0, 2 * np.pi, 21)
            kit.tube("rope", np.stack([np.full(21, s), 0.17 * np.cos(th), -0.10 + 0.22 * np.sin(th)], 1), 0.014, 6, 0.1, caps=False)
        self.yard = tp.Group()
        for g in kit.groups:
            m = tp.Mesh(kit.geometry(g), mats[g])
            m.cast_shadow = m.receive_shadow = True
            self.yard.add(m)
        ship.add(self.yard)
        # The sail, hung flat from it and let go.
        self._set_yard(0.0)
        u, v = np.meshgrid(np.linspace(-1, 1, NU), np.linspace(0, 1, NV))
        wide = FOOT + (HEAD - FOOT) * v
        P = self.at[None, None] + self.along * (u * wide)[..., None] + np.array([0, 1.0, 0]) * ((v - 1) * DEEP - 0.13)[..., None] + self.lee * 0.12
        P = P + self.lee * (0.9 * np.sin(np.pi * np.clip(v, 0, 1) ** 0.8) * (1 - u ** 2))[..., None]
        UV = np.stack([u * 0.5 + 0.5, v], -1)
        i = np.arange(NU * NV).reshape(NV, NU)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        odd = ((i[:-1, :-1] // NU + i[:-1, :-1] % NU) % 2 == 0).ravel()[:, None]
        tri = np.where(np.tile(odd, (1, 6)), np.stack([a, b, c, a, c, d], 1), np.stack([a, b, d, b, c, d], 1)).reshape(-1, 3)
        g = tp.BufferGeometry()
        g.set_attribute("position", P.reshape(-1, 3).astype(np.float32))
        g.set_attribute("normal", np.tile(self.lee, (NU * NV, 1)).astype(np.float32))
        g.set_attribute("uv", UV.reshape(-1, 2).astype(np.float32))
        g.set_index(tri.astype(np.uint32).reshape(-1))
        mat = tp.MeshStandardMaterial()
        mat.map, mat.normal_map, mat.roughness_map = paint.sail()
        mat.side = tp.Side.Double
        mat.translucency = 0.42                               # wool with the light behind it glows
        mat.translucency_color = tp.Color(1.0, 0.84, 0.68)
        self.sail = tp.Mesh(g, mat)
        self.sail.cast_shadow = self.sail.receive_shadow = True
        self.sail.frustum_culled = False
        ship.add(self.sail)
        p = tp.Cloth.Params()
        # Heavy wool, and wet (kg/m2). Full, it is drawn hard; but cloth that does not stretch has one shape for every wind
        # that fills it, so what is seen to move is the slack: as the wind comes and goes (update()), as the sheet, the
        # yard and the bowline give, and where a gust runs across it.
        p.substeps, p.areal_density = 10, 1.35
        p.stretch_compliance, p.bend_compliance = 2e-6, 4e-4
        p.damping, p.gustiness, p.flapping = 1.1, 0.26, 0.05
        self.cloth = tp.ClothMesh(g, p)
        self.geo = g
        of = np.array([self.cloth.particle_of(int(k)) for k in range(NU * NV)]).reshape(NV, NU)
        self.grid = of
        self.head, self.clews = of[-1], np.array([of[0, 0], of[0, -1]])
        # Her bowline: a bridle on the weather leech that holds the edge of the sail up to the wind, or it would curl in.
        self.held = [int(round(q * (NV - 1))) for q in (0.22, 0.42, 0.62, 0.82)]
        self.bowline = of[self.held, 0]
        self._pin()
        self.ropes = Lines(self._ropes(), mats["rope"])
        ship.add(self.ropes.mesh)

    def _rail(self, z):
        if z not in self._rails:
            self._rails[z] = hull.at_height(1.1, z, inside=-0.03)
        return self._rails[z]

    def _set_yard(self, dt):
        """The yard swings a little on its parrel with the gusts and her roll."""
        self.t += dt
        for q, w, z in ((self.sheet, 8.5, 0.32), (self.turn, 4.2, 0.45)):
            q[1] += (w * w * (self.load - q[0]) - 2 * z * w * q[1]) * dt
            q[0] += q[1] * dt
        self.swing = -0.075 * (self.turn[0] - 1)             # (pressed harder, the lee end of it goes forward)
        b = self.brace + self.swing
        # From the weather end (forward, to port) to the lee end (aft, to starboard).
        self.along = np.array([-math.cos(b), 0.020 * (self.turn[0] - 1), -math.sin(b)])
        self.lee = np.array([-math.sin(b), 0.0, math.cos(b)])
        self.at = np.array([0, YARD_Y, hull.MAST_Z]) + self.lee * 0.24
        self.yard.position.set(*map(float, self.at))
        self.yard.rotation.set(0.0, math.pi + (-b), 0.0)

    def _pin(self):
        u = np.linspace(-1, 1, NU)[:, None]
        head = self.at + self.along * (u * HEAD) + np.array([0, -0.12, 0]) + self.lee * 0.07
        s, g = np.clip(self.sheet[0] - 1, -1, 1), np.clip(self.turn[0] - 1, -1, 1)      # (the sheet gives, and the tack a little)
        self.clew = np.array([[2.42, 1.70 + 0.04 * s, 4.50 + 0.05 * s], [-3.02 - 0.16 * s, 1.92 + 0.24 * s, -3.72 + 0.42 * s]])
        q = np.array(self.held)[:, None] / (NV - 1)
        edge = self.clew[0] * (1 - q) + head[0] * q + (self.lee * (0.30 + 0.26 * s + 0.10 * g) + self.along * (0.10 - 0.10 * s)) * (4 * q * (1 - q))
        self.cloth.cloth.pin_many(np.concatenate([self.head, self.clews, self.bowline]), np.concatenate([head, self.clew, edge]).astype(np.float32))

    def _press(self, wind):
        """The wind as the cloth has it. A sail at an angle to the wind turns it, and is pressed on across itself harder
        than by the share that strikes it square on (its lift, which the solver's cross-flow law has not got): about as
        hard as by two thirds of the whole wind square on. What is left goes along it."""
        wind = np.asarray(wind, float)
        return self.lee * 0.66 * float(np.linalg.norm(wind)) + self.along * 0.30 * float(wind @ self.along)

    def _ropes(self):
        B = self._rail
        top = np.array([0, 10.35, hull.MAST_Z])
        P = self.cloth.cloth.positions
        edge = lambda ids: P[ids] if len(ids) else P
        out = []
        for s in (1, -1):
            for k, z in enumerate((-0.9, -2.0, -3.1)):
                slack = 0.0 if s > 0 else 0.10 + 0.03 * math.sin(1.1 * self.t + k)
                out.append((_line(top + (0, -0.12 * k, 0), np.array([s * B(z), 1.20, z]), slack), 0.015))
        out.append((_line(top + (0, 0.35, 0.05), np.array([0, 2.95, 11.75]), 0.05), 0.018))
        out.append((_line(top + (0, 0.30, -0.05), np.array([0, 2.75, -11.75]), 0.12), 0.015))
        w, l = self.at - self.along * 5.15, self.at + self.along * 5.15
        sway = 0.10 * math.sin(1.7 * self.t)
        out.append((_line(w, np.array([B(-5.5), 1.22, -5.5]), 0.16 + 0.4 * sway), 0.012))
        out.append((_line(l, np.array([-B(-7.0), 1.35, -7.0]), 0.30 + sway), 0.012))
        out.append((_line(self.clew[0], np.array([B(6.8), 1.50, 6.8]), 0.03), 0.015))
        out.append((_line(self.clew[0], np.array([B(1.8), 1.18, 1.8]), 0.10 + 0.3 * sway), 0.013))
        out.append((_line(self.clew[1], np.array([-B(-6.1), 1.25, -6.1]), 0.04), 0.016))
        out.append((_line(self.at + (0, 0.12, 0), top + (0, 0.2, 0.12), 0.0), 0.016))
        out.append((_line(top + (0.04, 0.15, -0.14), np.array([0.35, 0.45, -2.6]), 0.10), 0.015))
        meet = 0.80 * P[self.bowline].mean(0) + 0.20 * np.array([0.05, 2.75, 11.5])
        out.append((_line(meet, np.array([0.05, 2.75, 11.5]), 0.06), 0.011))
        out += [(_line(P[k].astype(float), meet, 0.0, 6), 0.008) for k in self.bowline]
        out.append((P[self.grid[:, 0]].astype(float), 0.017))             # boltropes down the leeches and along the foot
        out.append((P[self.grid[:, -1]].astype(float), 0.017))
        out.append((P[self.grid[0]].astype(float), 0.017))
        return out

    def update(self, dt, wind_ship, down_ship, lee=1.0, jerk=(0, 0, 0)):
        """wind_ship: the wind she feels, down_ship: the way down, jerk: how she is being thrown about up there (m/s2), all in
        her frame. lee: the share of the wind that finds its way down to her, less in a trough with a crest to windward."""
        c = self.cloth.cloth
        c.params.gravity = tp.Vector3(*(9.81 * np.asarray(down_ship, float) - np.clip(np.asarray(jerk, float), -9, 9)).tolist())
        # (the wind she feels comes and goes with her rolling; the sail has the mean of a second or so)
        self.felt = np.asarray(wind_ship, float) if not hasattr(self, "felt") else self.felt + (np.asarray(wind_ship, float) - self.felt) * (1 - math.exp(-dt / 1.2))
        t = self.t
        gust = 1 + 0.09 * math.sin(0.53 * t) * math.sin(0.19 * t + 1) + 0.07 * math.sin(1.31 * t + 2) + 0.035 * math.sin(2.9 * t + 0.7)
        k = lee * gust
        self.load += ((k * float(np.linalg.norm(self.felt)) / 22.0) ** 2 - self.load) * (1 - math.exp(-dt / 0.15))
        self._set_yard(dt)
        # With the wind gone light and fitful it no longer bends round her: it strikes the sail as it comes, at an angle,
        # the weather edge lifts and a fold runs aft through her, until the next crest lifts her into it and she fills.
        full = min(max((k - 0.54) / 0.28, 0.0), 1.0)
        full = full * full * (3 - 2 * full)
        c.set_wind(tp.Vector3(*map(float, k * (full * self._press(self.felt) + (1 - full) * (0.80 * self.felt - 0.16 * float(np.linalg.norm(self.felt)) * self.lee)))))
        self._pin()
        self.cloth.update(dt)
        self.ropes.update(self._ropes())

    def panels(self):
        """The sail as six flat pieces, in her frame: (6, 3, 3), each its centre and the halves of its two sides."""
        P = np.asarray(self.cloth.cloth.positions)[self.grid[[0, NV // 2, NV - 1]][:, [0, NU // 3, 2 * NU // 3, NU - 1]]].astype(float)
        a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
        return np.stack([(a + b + c + d) / 4, (b + d - a - c) / 4, (c + d - a - b) / 4], -2).reshape(-1, 3, 3)

    def settle(self, wind_ship, seconds=4.0):
        for _ in range(int(seconds * 60)):
            self._set_yard(1 / 60)
            self.cloth.cloth.set_wind(tp.Vector3(*map(float, self._press(wind_ship))))
            self._pin()
            self.cloth.cloth.step(1 / 60)
        self.cloth.write()
        self.ropes.update(self._ropes())
