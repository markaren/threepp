"""Small mesh builder: grids, sweeps and boards gathered by material, then one BufferGeometry each."""
import math

import numpy as np

import threepp as tp


def unit(v, axis=-1):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def smooth_path(pts, n):
    """n points along a centripetal Catmull-Rom curve through pts, evenly spaced by length."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)])
    out = []
    for i in range(1, len(p) - 2):
        s = np.linspace(t[i], t[i + 1], 24, endpoint=False)[:, None]
        a1 = (t[i] - s) / (t[i] - t[i - 1]) * p[i - 1] + (s - t[i - 1]) / (t[i] - t[i - 1]) * p[i]
        a2 = (t[i + 1] - s) / (t[i + 1] - t[i]) * p[i] + (s - t[i]) / (t[i + 1] - t[i]) * p[i + 1]
        a3 = (t[i + 2] - s) / (t[i + 2] - t[i + 1]) * p[i + 1] + (s - t[i + 1]) / (t[i + 2] - t[i + 1]) * p[i + 2]
        b1 = (t[i + 1] - s) / (t[i + 1] - t[i - 1]) * a1 + (s - t[i - 1]) / (t[i + 1] - t[i - 1]) * a2
        b2 = (t[i + 2] - s) / (t[i + 2] - t[i]) * a2 + (s - t[i]) / (t[i + 2] - t[i]) * a3
        out.append((t[i + 1] - s) / (t[i + 1] - t[i]) * b1 + (s - t[i]) / (t[i + 1] - t[i]) * b2)
    c = np.vstack(out + [p[-2][None]])
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    u = np.linspace(0, d[-1], n)
    return np.stack([np.interp(u, d, c[:, k]) for k in range(c.shape[1])], 1)


def frames(path, up):
    """Tangent, side and up along a path, the side kept as near as it goes to up x tangent."""
    t = unit(np.gradient(path, axis=0))
    up = np.broadcast_to(np.asarray(up, float), path.shape)
    s = unit(np.cross(up, t))
    return t, s, np.cross(t, s)


class Kit:
    def __init__(self):
        self.groups = {}

    def add(self, group, P, N, UV, I, C=None):
        P = np.asarray(P, np.float32).reshape(-1, 3)
        g = self.groups.setdefault(group, dict(P=[], N=[], UV=[], C=[], I=[], n=0))
        C = np.ones(3) if C is None else np.asarray(C, float)
        C = np.broadcast_to(C if C.ndim != 1 or C.size != len(P) else C[:, None], (len(P), 3))
        g["P"].append(P)
        g["N"].append(np.asarray(N, np.float32).reshape(-1, 3))
        g["UV"].append(np.asarray(UV, np.float32).reshape(-1, 2))
        g["C"].append(np.asarray(C, np.float32))
        g["I"].append(np.asarray(I, np.int64).reshape(-1, 3) + g["n"])
        g["n"] += len(P)

    def grid(self, group, P, UV, C=None, out=None, N=None):
        """A sheet of points P[a, b, 3]. `out` (a point or directions) says which way is outside."""
        P = np.asarray(P, float)
        na, nb = P.shape[:2]
        if N is None:
            da, db = np.gradient(P, axis=0), np.gradient(P, axis=1)
            N = unit(np.cross(da, db))
        idx = np.arange(na * nb).reshape(na, nb)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        I = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        if out is not None:
            out = np.asarray(out, float)
            way = (P - out) if out.ndim == 1 and out.shape == (3,) else out
            if np.sum(N * way) < 0:
                N = -N
        Q = P.reshape(-1, 3)
        f = np.cross(Q[I[:, 1]] - Q[I[:, 0]], Q[I[:, 2]] - Q[I[:, 0]])
        if np.sum(f * N.reshape(-1, 3)[I[:, 0]]) < 0:
            I = I[:, ::-1]
        if C is not None and np.ndim(C) == 2 and np.shape(C) == (na, nb):
            C = np.repeat(np.asarray(C).reshape(-1, 1), 3, 1)
        self.add(group, Q, N, UV, I, C)

    def sweep(self, group, path, section, up=(0, 1, 0), tile=1.0, C=None, caps=True, flat=True, scale=None):
        """A closed section (m, 2: side, up) carried along a path; scale (n,) or (n, 2) sizes it on the way."""
        path, section = np.asarray(path, float), np.asarray(section, float)
        n, m = len(path), len(section)
        _, s, u = frames(path, up)
        scale = np.ones((n, 2)) if scale is None else np.broadcast_to(np.asarray(scale, float).reshape(n, -1), (n, 2))
        along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) / tile
        ring = np.vstack([section, section[:1]])
        girth = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]) / tile
        P = path[:, None] + s[:, None] * (ring[None, :, :1] * scale[:, None, :1]) + u[:, None] * (ring[None, :, 1:] * scale[:, None, 1:])
        if flat:
            for k in range(m):
                uv = np.stack(np.broadcast_arrays(girth[None, k:k + 2], along[:, None]), -1)
                self.grid(group, P[:, k:k + 2], uv, C, out=P[:, k:k + 2] - path[:, None])
        else:
            c = (ring[:, 0][None, :, None] * s[:, None] + ring[:, 1][None, :, None] * u[:, None])
            uv = np.stack(np.broadcast_arrays(girth[None, :], along[:, None]), -1)
            self.grid(group, P, uv, C, N=unit(c), out=c)
        if caps:
            for e, sign in ((0, -1), (n - 1, 1)):
                t = unit(path[min(e + 1, n - 1)] - path[max(e - 1, 0)]) * sign
                Q = np.vstack([path[e], P[e, :m]])
                I = np.array([[0, 1 + k, 1 + (k + 1) % m] for k in range(m)])
                f = np.cross(Q[I[0, 1]] - Q[0], Q[I[0, 2]] - Q[0])
                if f @ t < 0:
                    I = I[:, ::-1]
                uv = np.vstack([[0, 0], section]) / tile
                self.add(group, Q, np.tile(t, (m + 1, 1)), uv, I, C if C is None or np.ndim(C) <= 1 and np.size(C) in (1, 3) else None)

    def board(self, group, a, b, width, thick, up=(0, 1, 0), tile=1.0, C=None, chamfer=0.006, uv0=None, bow=0.0, n=2):
        """A sawn board from a to b with its edges eased."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0, 1, max(n, 2))[:, None]
        path = a + (b - a) * t
        if bow:
            path = path + np.asarray(up, float) * bow * np.sin(np.pi * t)
        w, h, c = width / 2, thick / 2, min(chamfer, width / 4, thick / 3)
        sec = [(-w + c, -h), (w - c, -h), (w, -h + c), (w, h - c), (w - c, h), (-w + c, h), (-w, h - c), (-w, -h + c)]
        k = self.groups.get(group, {}).get("n", 0)
        self.sweep(group, path, sec, up, tile, C)
        if uv0 is not None:
            g = self.groups[group]
            done = 0
            for i in range(len(g["UV"]) - 1, -1, -1):
                done += len(g["UV"][i])
                g["UV"][i] = g["UV"][i] + np.asarray(uv0, np.float32)
                if g["n"] - done <= k:
                    break

    def tube(self, group, path, radius, sides=8, tile=1.0, C=None, caps=True, up=(0.13, 0.91, 0.39)):
        a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        r = np.broadcast_to(np.asarray(radius, float), (len(path),))
        self.sweep(group, path, np.stack([np.cos(a), np.sin(a)], 1) * r.max(), up, tile, C, caps, flat=False, scale=r / r.max())

    def geometry(self, group):
        g = self.groups[group]
        P, N, UV, C = (np.concatenate(g[k]).astype(np.float32) for k in ("P", "N", "UV", "C"))
        I = np.concatenate(g["I"]).astype(np.uint32)
        geo = tp.BufferGeometry()
        geo.set_attribute("position", P)
        geo.set_attribute("normal", N)
        geo.set_attribute("uv", UV)
        geo.set_attribute("color", C)
        geo.set_index(I.reshape(-1))
        return geo
