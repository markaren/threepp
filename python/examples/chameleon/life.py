"""What it does: looks about with each eye on its own, breathes, rocks as it walks, changes colour."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import rig


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Eye:
    """Long stares and quick jumps between them, never in step with the other eye."""

    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.t, self.to, self.took = [0.0], [(18.0, 2.0)], [0.2]
        while self.t[-1] < 600:
            self.t.append(self.t[-1] + r.uniform(0.55, 1.1) + r.exponential(0.8))
            far = r.random() < 0.35
            self.to.append((float(np.clip(r.normal(12, 34 if far else 22), -46, 60)), float(np.clip(r.normal(3, 17), -36, 40))))
            self.took.append(r.uniform(0.13, 0.24))

    def at(self, t):
        k = max(int(np.searchsorted(self.t, t, side="right")) - 1, 0)
        a = np.array(self.to[max(k - 1, 0)])
        b = np.array(self.to[k])
        s = ease((t - self.t[k]) / self.took[k])
        return tuple(a + (b - a) * s)


@lru_cache(maxsize=None)
def _phases(seed):
    return tuple(np.random.default_rng(seed).uniform(0, 6.28, 3))


def drift(t, seed, rate=0.25):
    """A slow wander, about -1..1."""
    p = _phases(seed)
    return float(0.55 * np.sin(6.283 * rate * t + p[0]) + 0.30 * np.sin(6.283 * rate * 1.73 * t + p[1]) + 0.15 * np.sin(6.283 * rate * 2.91 * t + p[2]))


class Life:
    def __init__(self, seed=3):
        self.eyes = Eye(seed), Eye(seed + 11)

    def pose(self, t, cycle=0.0, going=0.0, look=None, gaze=None):
        """t seconds, cycle how far the walk has got, going 0..1 how much it is walking now.
        look: (yaw, pitch) the head is drawn toward; gaze overrides the eyes."""
        c = 6.283 * cycle
        # the spine swings with the legs: each shoulder is carried forward as its foot reaches, the hips the other way
        sway = np.sin(c + 0.15)
        bend = going * 11.0 * sway
        # a slow unsteady rocking, like a leaf in a light wind, never on a beat
        rock = (0.35 + 0.65 * going) * drift(t, 21, 0.42)
        tip = going * 1.1 * np.sin(2 * c - 0.6) + 0.45 * rock
        head = np.array([7 * drift(t, 5, 0.09) + 5, 3 * drift(t, 6, 0.11) - 1, 2.5 * drift(t, 7, 0.07)])
        if look is not None:
            head[:2] = 0.25 * head[:2] + 0.75 * np.asarray(look)
        # the body moves under a head that stays where it is
        head[0] += 0.5 * bend * 0.85
        head[1] -= 0.8 * tip
        feet = rig.feet_at(cycle)
        return rig.Pose(
            x=rig.STRIDE * cycle + 0.010 * going * np.sin(2 * c + 0.9) + 0.014 * rock,
            y=rig.STAND + going * 0.009 * np.sin(2 * c + 2.2) + 0.004 * np.sin(6.283 * 0.36 * t),
            z=going * 0.030 * np.sin(c - 0.35) + 0.010 * drift(t, 8, 0.13),
            pitch=2.0 + tip, roll=going * 3.6 * np.sin(c - 0.35) + 0.9 * drift(t, 9, 0.12),
            bend=bend, breath=np.sin(6.283 * 0.36 * t), head=tuple(head),
            tail_curl=1.0 - 0.13 * going - 0.035 * (1 + drift(t, 10, 0.10)), tail_droop=34 - 7 * going + 1.6 * drift(t, 12, 0.13),
            tail_side=20 + 3 * drift(t, 13, 0.08), tail_sway=2.5 * drift(t, 14, 0.15) - 6 * going * np.sin(c - 0.9),
            gaze=gaze if gaze is not None else tuple(e.at(t) for e in self.eyes), feet=feet)


def pace(t):
    """How fast it feels like going, about 1: it wanders, it does not pulse."""
    return 1 + 0.16 * drift(t, 22, 0.17)


def walk(t, start, stop, rate=0.27):
    """(cycle, going) for a walk between two times. It ends on a half cycle, where all four feet are down."""
    def speed(u):
        return np.array([rig.glide(start, start + 1.3, x) * (1 - rig.glide(stop - 1.5, stop, x)) * pace(x) for x in np.atleast_1d(u)])
    whole = np.linspace(start, stop, 600)
    run = np.concatenate([[0], np.cumsum(0.5 * (speed(whole)[1:] + speed(whole)[:-1]) * np.diff(whole))]) if (start, stop) not in _RUNS else None
    if run is not None:
        _RUNS[(start, stop)] = run * (max(round(run[-1] * rate * 2), 1) / 2 / run[-1])
    going = rig.glide(start, start + 1.1, t) * (1 - rig.glide(stop - 1.1, stop + 0.2, t))
    from scipy.interpolate import CubicSpline
    key = (start, stop, "curve")
    if key not in _RUNS:
        _RUNS[key] = CubicSpline(whole, _RUNS[(start, stop)], bc_type="clamped")
    return float(_RUNS[key](np.clip(t, start, stop))), float(going)


_RUNS = {}
