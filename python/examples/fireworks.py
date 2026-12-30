"""
fireworks -- a New Year's show over a bay between snowy mountains.

Shells go up from a raft on the water: balls of stars, a ring, palms, and
willows whose long tails hang down towards the sea. Every burst is also a lamp,
so the snow and the water flash in the colour of each shell, and the smoke it
leaves behind is lit by the ones that follow.

    python fireworks.py

Drag to orbit, scroll to zoom. The show takes half a minute and starts over by
itself; SPACE starts it as soon as the last spark is out. Needs a Vulkan build
and a display (`ParticleField` draws nothing in the GL renderer).

IN ANOTHER SCENE
----------------
Once, when the scene is built::

    from fireworks import FireworkShow, new_year
    show = FireworkShow(scene, (x, y, z), new_year(t0))

and before every `renderer.render`::

    show.update(t)

The show is a CLOSED FORM in `t`: where a spark is follows from the time alone,
nothing is integrated. Any `t` may be asked for in any order, so a film can seek
straight to the finale and gets the same picture in every run.

HOW IT IS BUILT
---------------
All sparks are ONE `tp.ParticleField` whose slots never change owner. A shell
has the sparks it sheds on its way up, its stars, and a tail behind each star:
the star's own path, looked up at earlier times. That promise
(`host_stable_slots`) is what lets the field draw a fast spark as a streak.

  * COLOUR is written once per slot (`Config.attributes`). A star that turns
    from red to silver is two slots at the same place, one of them dead.
  * FADING is done by size, because a host-driven spark has no age the renderer
    knows of: the stars shrink, each over a life of its own, and the ball goes
    out star by star.
  * SMOKE is a second field, drawn as a volume that the lamps shine into.

Creating a field or a lamp rebuilds the scene's entries, so all of them are made
at the start, and a shell that is not burning costs next to nothing.

SEEN FROM FURTHER AWAY
----------------------
The sizes are for a camera about 240 m from the raft, where a star covers three
or four pixels. A star smaller than two pixels disappears, however bright it is:
raise `size_scale`, and bring `intensity` down, or the many sparks on top of one
another add up to a white disc.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Appended, not inserted, so a caller run from elsewhere still gets its own
# modules first and `demo_common` (standalone only) resolves either way.
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import threepp as tp

GRAVITY = np.array([0.0, -9.81, 0.0])
FUSE = (1.0, 0.62, 0.26)            # a shell on its way up is gold, whatever it will be

RED = (1.0, 0.10, 0.06)
GREEN = (0.16, 1.0, 0.22)
BLUE = (0.14, 0.38, 1.0)
VIOLET = (0.72, 0.22, 1.0)
SILVER = (0.86, 0.93, 1.0)
GOLD = (1.0, 0.66, 0.24)
AMBER = (1.0, 0.34, 0.07)

# speed (m/s) over drag (1/s) is how far the stars get, 1 / drag how soon.
# tail_n sparks follow each star, the last of them tail_s seconds behind it.
KINDS = {
    "peony": dict(stars=420, speed=100.0, drag=2.3, life=2.4, tail_n=10, tail_s=0.20, star_radius=0.62),
    "willow": dict(stars=130, speed=62.0, drag=1.35, life=5.2, tail_n=40, tail_s=1.7, star_radius=0.46),
    "palm": dict(stars=15, speed=84.0, drag=1.5, life=3.4, tail_n=70, tail_s=1.0, star_radius=0.95),
    "ring": dict(stars=110, speed=96.0, drag=2.3, life=2.3, tail_n=10, tail_s=0.20, star_radius=0.72),
}


class Shell:
    """The cue for one shell. Times are absolute scene seconds.

      kind        "peony" (a ball of stars), "willow" (few stars, long hanging
                  tails), "palm" (a dozen thick arms) or "ring"
      apex        where it bursts, metres above the launch point
      drift       and metres to the side of it, (x, z)
      head, tail  the colour of a star, and of the end of its tail
      turn        the star's colour later in its life (None: the same)
      light_peak  the burst as a lamp, in candela
      crackle     the last share of a star's life in which it spits, 0..1
      tilt        how a ring lies, radians about x and z

    Any of the numbers in `KINDS` can be given as well, to change this shell only.
    """

    RISE_SPARKS = 56

    def __init__(self, t_launch, apex=80.0, kind="peony", drift=(0.0, 0.0), rise=1.9, head=GOLD, tail=AMBER, turn=None,
                 light_peak=6500.0, crackle=0.0, tilt=(0.5, 0.0), **numbers):
        unknown = set(numbers) - set(KINDS[kind])
        if unknown:
            raise TypeError(f"Shell: unknown {', '.join(sorted(unknown))}")
        self.__dict__.update({**KINDS[kind], **numbers})
        self.t_launch, self.rise = float(t_launch), float(rise)
        self.kind, self.apex, self.drift, self.tilt = kind, float(apex), drift, tilt
        self.head, self.tail, self.turn = head, tail, turn
        self.light_peak, self.crackle = float(light_peak), float(crackle)

    @property
    def t_burst(self):
        return self.t_launch + self.rise

    @property
    def t_end(self):
        """The last instant this shell puts a spark in the picture."""
        return self.t_burst + self.life * 1.15 + self.tail_s + 0.05

    @property
    def slots(self):
        heads = self.stars * (2 if self.turn else 1)
        return self.RISE_SPARKS + heads + self.stars * self.tail_n


def new_year(t0=0.0):
    """The cue sheet: a few shells alone, then pairs, and a finale that ends in
    gold and silver hanging over the water. The first burst is at t0 + 2."""
    shells = []

    def burst(t, **cue):
        shells.append(Shell(t0 + t - 1.9, rise=1.9, **cue))

    burst(2.0, kind="peony", apex=92, drift=(-14, 0), head=RED, tail=AMBER, turn=SILVER)
    burst(4.6, kind="ring", apex=84, drift=(34, 6), head=BLUE, tail=(0.05, 0.10, 0.5), tilt=(1.1, 0.5))
    burst(4.7, kind="peony", apex=84, drift=(34, 6), stars=90, speed=42, life=1.7, light_peak=1.0)     # the ring's heart
    burst(7.2, kind="willow", apex=108, drift=(-6, 0), light_peak=6000)
    burst(11.0, kind="peony", apex=78, drift=(-52, 8), head=GREEN, tail=(0.02, 0.3, 0.08), turn=GOLD)
    burst(11.7, kind="palm", apex=86, drift=(48, -6), head=SILVER, tail=GOLD)
    burst(14.2, kind="peony", apex=100, drift=(4, 0), head=VIOLET, tail=(0.25, 0.03, 0.4), turn=RED, stars=560)
    burst(16.6, kind="peony", apex=74, drift=(-60, 0), head=BLUE, tail=(0.04, 0.1, 0.45), turn=SILVER, stars=320)
    burst(17.0, kind="peony", apex=74, drift=(60, 0), head=BLUE, tail=(0.04, 0.1, 0.45), turn=SILVER, stars=320)
    burst(18.6, kind="palm", apex=96, drift=(-26, 0))
    burst(19.1, kind="peony", apex=88, drift=(30, 0), head=RED, tail=AMBER, crackle=0.45)
    burst(20.0, kind="willow", apex=96, drift=(-40, 4), head=SILVER, tail=GOLD, light_peak=2600)
    burst(20.5, kind="willow", apex=106, drift=(2, 0), stars=190, speed=74, life=6.0, light_peak=5500)
    burst(21.0, kind="willow", apex=94, drift=(44, -4), head=SILVER, tail=GOLD, light_peak=2600)
    return shells


class FireworkShow:
    """Shells fired from one point.

      scene       the tp.Scene; two particle fields and a lamp per shell go in
      launch_pos  (x, y, z) world metres
      shells      a sequence of `Shell`, for instance `new_year(t0)`
      seed        every direction, life and twinkle is drawn from this
      intensity   how bright a spark is
      size_scale  and how big, for a camera at another distance
    """

    PUFFS = 420                     # of smoke, for each shell
    SMOKE_LIFE = 16.0

    def __init__(self, scene, launch_pos, shells, seed=11, intensity=1.0, size_scale=1.0):
        self.origin = np.array(launch_pos, np.float64)
        self.shells = list(shells)
        self.capacity = sum(sh.slots for sh in self.shells)

        # Everything random is drawn here and never again: `update` is then a
        # function of the time alone.
        rgba = np.ones((self.capacity, 4), np.float32)
        self._base, self._stars = [], []
        n = 0
        for i, sh in enumerate(self.shells):
            self._base.append(n)
            self._stars.append(self._draw_stars(sh, np.random.default_rng(seed * 7919 + i * 101)))
            rgba[n:n + sh.slots, :3] = self._colours(sh)
            n += sh.slots

        # ---- the sparks ----------------------------------------------------- #
        cfg = tp.ParticleField.Config()
        cfg.capacity = self.capacity
        cfg.ownership = tp.ParticleField.Ownership.HostRing
        cfg.w_semantic = tp.ParticleField.WSemantic.Radius      # w is the radius, w < 0 a dead slot
        cfg.uniform_radius = 0.45
        cfg.host_stable_slots = True                            # without it no streaks
        cfg.attributes = True                                   # a colour for every slot
        self.field = tp.ParticleField.create(cfg)
        self.field.name = "fireworks"
        self.field.frustum_culled = False
        self.field.set_attributes(rgba)
        self.field.set_billboard_repr(tp.Color(1, 1, 1), tp.Color(1, 1, 1), float(intensity), float(size_scale))
        b = self.field.billboard_repr
        b.softness = 0.22
        b.bright_jitter = 0.45
        b.stretch_seconds = 0.030
        b.stretch_max = 18.0
        b.stretch_max_screen = 0.05
        b.near_fade = 2.5
        b.glow = 0.6
        b.glow_threshold = 0.0
        scene.add(self.field)
        self.buf = np.zeros((self.capacity, 4), np.float32)
        self.buf[:, :3], self.buf[:, 3] = self.origin, -1.0

        # ---- the lamps ------------------------------------------------------ #
        # The sparks are drawn late and light nothing: what the snow and the
        # water see of a burst is its lamp.
        self.lights = []
        for _ in self.shells:
            lamp = tp.PointLight(tp.Color(*FUSE), 0.0, 4000.0)
            lamp.cast_shadow = False
            lamp.position.set(*map(float, self.origin))
            scene.add(lamp)
            self.lights.append(lamp)

        # ---- the smoke ------------------------------------------------------ #
        cfg = tp.ParticleField.Config()
        cfg.capacity = self.PUFFS * len(self.shells)
        cfg.ownership = tp.ParticleField.Ownership.HostRing
        cfg.w_semantic = tp.ParticleField.WSemantic.Radius
        cfg.uniform_radius = 6.0
        self.smoke = tp.ParticleField.create(cfg)
        self.smoke.name = "firework smoke"
        self.smoke.frustum_culled = False
        x, y, z = map(float, self.origin)
        self.smoke.set_density_repr(tp.Vector3(x + 20.0, y + 90.0, z), tp.Vector3(170.0, 90.0, 90.0), 0.026, 128)
        self.smoke.density_repr.anisotropy = 0.35
        scene.add(self.smoke)
        rng = np.random.default_rng(seed + 5)
        way = rng.normal(size=(len(self.shells), self.PUFFS, 3))
        way /= np.linalg.norm(way, axis=2, keepdims=True)
        self._puffs = way * (0.25 + 0.75 * rng.random((len(self.shells), self.PUFFS, 1)) ** 0.5)
        self.smoke_buf = np.zeros((cfg.capacity, 4), np.float32)

        self._prev_t = None
        self.update(min(sh.t_launch for sh in self.shells) - 1.0)

    @property
    def t_end(self):
        return max(sh.t_end for sh in self.shells)

    # ---------------------------------------------------------------------- #
    #  Drawn once
    # ---------------------------------------------------------------------- #
    @staticmethod
    def _draw_stars(sh, rng):
        n = sh.stars
        if sh.kind == "ring":
            a = (np.arange(n) + 0.3 * rng.random(n)) * 2 * math.pi / n
            way = np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1)
            spread = 0.97 + 0.06 * rng.random(n)
            ax, az = sh.tilt
        else:
            # A Fibonacci ball: directions drawn at random clump into blotches.
            k = np.arange(n) + 0.5
            y = 1 - 2 * k / n
            r = np.sqrt(np.clip(1 - y * y, 0, 1))
            phi = k * math.pi * (3 - math.sqrt(5))
            way = np.stack([r * np.cos(phi), y, r * np.sin(phi)], 1)
            way += rng.normal(size=(n, 3)) * (0.10 if sh.kind == "palm" else 0.03)
            if sh.kind == "palm":                               # its arms go up and out, and hang
                way[:, 1] = np.abs(way[:, 1]) * 0.9 + 0.1
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            # Stars of one speed make a soap bubble; the spread gives it depth.
            spread = 0.86 + 0.24 * rng.random(n)
            ax, az = (0.0, 0.0) if sh.kind == "palm" else rng.random(2) * 6.28
        ca, sa, cb, sb = math.cos(ax), math.sin(ax), math.cos(az), math.sin(az)
        way = way @ np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]]) @ np.array([[cb, sb, 0], [-sb, cb, 0], [0, 0, 1]])
        ago = (np.arange(1, sh.tail_n + 1) / sh.tail_n) ** 1.15 * sh.tail_s
        return dict(
            v0=way * (sh.speed * spread)[:, None],
            life=sh.life * (0.70 + 0.42 * rng.random(n)),
            radius=sh.star_radius * (0.75 + 0.5 * rng.random(n)),
            twinkle=16 + 22 * rng.random(n),
            phase=rng.random(n) * 6.28,
            tail_ago=ago[None, :] * (0.9 + 0.2 * rng.random((n, sh.tail_n))),
            tail_way=rng.normal(size=(n, sh.tail_n, 3)) * 0.35,
            tail_size=0.55 + 0.45 * rng.random((n, sh.tail_n)),
            rise_ago=np.arange(sh.RISE_SPARKS) * 0.013 * (0.75 + 0.5 * rng.random(sh.RISE_SPARKS)),
            rise_way=(rng.random((sh.RISE_SPARKS, 3)) - 0.5) * 2.4,
            flash_way=rng.normal(size=(sh.RISE_SPARKS, 3)) * 0.5)

    @staticmethod
    def _colours(sh):
        """One colour a slot, in the order `update` fills them."""
        head, tail = np.array(sh.head), np.array(sh.tail)
        parts = [np.tile(np.array(FUSE), (sh.RISE_SPARKS, 1)), np.tile(head * 1.5, (sh.stars, 1))]
        if sh.turn:
            parts.append(np.tile(np.array(sh.turn) * 1.5, (sh.stars, 1)))
        u = ((np.arange(1, sh.tail_n + 1) / sh.tail_n)[None, :, None]) ** 0.7
        along = (head * (1 - u) + tail * u) * (1.0 - 0.75 * u)
        parts.append(np.broadcast_to(along, (sh.stars, sh.tail_n, 3)).reshape(-1, 3))
        return np.concatenate(parts)

    # ---------------------------------------------------------------------- #
    #  Where things are
    # ---------------------------------------------------------------------- #
    def _shell_at(self, sh, tau):
        """The shell `tau` seconds after its launch: it slows to a stop at the apex."""
        u = np.clip(np.asarray(tau, np.float64) / sh.rise, 0, 1)
        return np.stack([self.origin[0] + sh.drift[0] * u,
                         self.origin[1] + sh.apex * (2 * u - u * u),
                         self.origin[2] + sh.drift[1] * u], -1)

    @staticmethod
    def _star_at(sh, centre, v0, s):
        """Stars `s` seconds after the burst: dv/dt = g - drag v, solved."""
        fall = GRAVITY / sh.drag
        return centre + (v0 - fall) * ((1 - np.exp(-sh.drag * s)) / sh.drag)[..., None] + fall * s[..., None]

    # ---------------------------------------------------------------------- #
    def update(self, t):
        """The show at scene time `t` (seconds), any `t`, before the frame is rendered."""
        t = float(t)
        self.buf[:, 3] = -1.0
        for i, sh in enumerate(self.shells):
            lamp, first = self.lights[i], self._base[i]
            tau = t - sh.t_launch
            if tau < 0 or t > sh.t_end:
                self.buf[first:first + sh.slots, :3] = self.origin
                lamp.intensity = 0.0
            elif tau < sh.rise:
                self._rising(sh, self._stars[i], first, tau)
                lamp.color = tp.Color(*FUSE)
                lamp.position.set(*map(float, self._shell_at(sh, tau)))
                lamp.intensity = 40.0
            else:
                s = tau - sh.rise
                centre = self._shell_at(sh, sh.rise)
                self._burst(sh, self._stars[i], first, centre, s)
                lamp.color = tp.Color(*sh.head)
                lamp.position.set(*map(float, centre + np.array([0.0, -3.0 * s, 0.0])))
                # A hard flash over the slower glow of the burning stars.
                glow = 1.3 * math.exp(-s / 0.09) + 0.55 * math.exp(-s / (0.36 * sh.life))
                lamp.intensity = sh.light_peak * glow * max(0.0, 1 - (s / (sh.life * 1.15)) ** 3)

        # What a streak's length is measured over. After a seek there is no step
        # before this one.
        dt = 1 / 60
        if self._prev_t is not None and 1e-4 < t - self._prev_t < 0.2:
            dt = t - self._prev_t
        self._prev_t = t
        self.field.submit(self.buf, dt)
        self._drift_smoke(t, dt)

    def _rising(self, sh, st, first, tau):
        n = sh.RISE_SPARKS
        ago = st["rise_ago"]
        at = self._shell_at(sh, tau - ago) + st["rise_way"] * ago[:, None]
        at[:, 1] -= 2.2 * ago * ago
        size = 0.5 * (1 - 0.8 * np.arange(n) / n) * min(1.0, tau / 0.2)
        self.buf[first:first + n, :3] = at
        self.buf[first:first + n, 3] = np.where(tau >= ago, size, -1.0)
        # The stars wait inside the shell: born elsewhere they would streak in.
        self.buf[first + n:first + sh.slots, :3] = self._shell_at(sh, tau)

    def _burst(self, sh, st, first, centre, s):
        buf, n = self.buf, sh.stars

        # The flash, on the slots of the sparks the shell shed on its way up.
        rows = slice(first, first + sh.RISE_SPARKS)
        left = max(0.0, 1 - s / 0.22)
        buf[rows, :3] = centre + st["flash_way"] * (1 + 30 * s)
        buf[rows, 3] = 1.6 * left * left if left > 0 else -1.0

        # The stars.
        age = s / st["life"]
        size = st["radius"] * np.clip(1 - age, 0, 1) ** 0.5
        if s < 0.15:
            size = size * (1 + 1.8 * (1 - s / 0.15))
        if sh.crackle:                                          # hard on, hard off
            on = np.sin(st["twinkle"] * 5 * s + 9 * st["phase"]) > 0.45
            size = np.where(age > 1 - sh.crackle, st["radius"] * np.where(on, 1.5, 0.12), size)
        else:
            size = size * (1 - 0.45 * np.clip((age - 0.3) / 0.3, 0, 1) * np.sin(st["twinkle"] * s + st["phase"]) ** 2)
        size = np.where(age < 1, np.maximum(size, 0.0), -1.0)
        at = self._star_at(sh, centre, st["v0"], np.full(n, s))
        j = rows.stop
        if sh.turn:                                             # two slots a star, one of them dead
            early = age < 0.42
            buf[j:j + n, :3], buf[j:j + n, 3] = at, np.where(early, size, -1.0)
            j += n
            buf[j:j + n, :3], buf[j:j + n, 3] = at, np.where(early, -1.0, size)
        else:
            buf[j:j + n, :3], buf[j:j + n, 3] = at, size
        j += n

        # The tails: each star's own path at earlier times, sagging a little.
        ago = st["tail_ago"]
        then = s - ago
        at = self._star_at(sh, centre, st["v0"][:, None, :], np.maximum(then, 0.0)) + st["tail_way"] * ago[..., None]
        at[..., 1] -= 0.9 * ago * ago
        age = then / st["life"][:, None]
        size = st["radius"][:, None] * st["tail_size"] * (0.85 - 0.6 * ago / sh.tail_s) * np.clip(1 - age, 0, 1) ** 0.5
        rows = slice(j, j + n * sh.tail_n)
        buf[rows, :3] = at.reshape(-1, 3)
        buf[rows, 3] = np.where((then > 0) & (age < 1), size, -1.0).reshape(-1)

    def _drift_smoke(self, t, dt):
        for i, sh in enumerate(self.shells):
            rows = slice(i * self.PUFFS, (i + 1) * self.PUFFS)
            s = t - sh.t_burst
            if s < 0 or s > self.SMOKE_LIFE:
                self.smoke_buf[rows, 3] = -1.0
                continue
            reach = 0.75 * sh.speed / sh.drag * (1 - math.exp(-2 * s)) + 0.8 * s
            centre = self._shell_at(sh, sh.rise) + np.array([2.4 * s, -0.5 * s, 0.4 * s])
            self.smoke_buf[rows, :3] = centre + self._puffs[i] * reach
            self.smoke_buf[rows, 3] = 7.0 * min(1.0, s / 0.5) * max(0.0, 1 - s / self.SMOKE_LIFE) ** 0.5
        self.smoke.submit(self.smoke_buf, dt)


# --------------------------------------------------------------------------- #
#  The bay
# --------------------------------------------------------------------------- #
def add_night(scene, renderer):
    """A clear winter night: nearly black overhead, a cold band low down, a weak moon."""
    low, high = np.array([0.0105, 0.0160, 0.0290]), np.array([0.0013, 0.0024, 0.0065])
    elevation = np.linspace(-math.pi / 2, math.pi / 2, 128)[:, None, None]
    up = np.clip(np.sin(elevation), 0.0, 1.0) ** 0.45
    sky = np.ones((128, 256, 4), np.float32)
    sky[..., :3] = low * (1 - up) + high * up
    scene.environment = scene.background = tp.float_texture(sky)
    scene.set_fog_exp2(tp.Color(*low), 0.00016)
    renderer.set_height_fog(density=0.0016, base_y=0.0, falloff=14.0, noise_amount=0.5)
    renderer.starfield = 0.22
    moon = tp.DirectionalLight(0xa8c4ff, 0.16)
    moon.position.set(-600.0, 700.0, -500.0)
    scene.add(moon)


def add_mountains(scene):
    """Snowy mountains all round, with water to their feet."""
    o = tp.MountainBackdropOptions()
    o.inner_radius, o.full_radius, o.outer_radius = 620.0, 1700.0, 5200.0
    o.height, o.crest_height, o.feature_scale = 500.0, 120.0, 900.0
    o.seed, o.segments = 21, 1536
    o.shading = tp.MountainBackdropOptions.Shading.Textured
    o.snow_slope = 0.34
    mountains = tp.MountainBackdrop(o)
    scene.add(mountains)
    return mountains


def add_cabins(scene, mountains):
    """Two hamlets on the far shore, and a few cabins on their own: they tell how big all this is."""
    walls = tp.MeshStandardMaterial(color=0x5a1812, roughness=0.9)
    snow = tp.MeshStandardMaterial(color=0xe8eef6, roughness=0.9)
    window = tp.MeshStandardMaterial(color=0xffb45a, roughness=0.9, emissive=0xffb45a, emissive_intensity=5.0)
    pane = tp.BoxGeometry(1.5, 1.6, 0.1)
    parts = ((tp.BoxGeometry(9.0, 7.0, 7.0), walls, (0.0, 1.5, 0.0), 0.0),
             (tp.CylinderGeometry(0.1, 6.6, 3.6, 4), snow, (0.0, 6.7, 0.0), math.pi / 4),
             (pane, window, (-2.2, 2.6, -3.55), 0.0),
             (pane, window, (2.0, 2.6, -3.55), 0.0))
    rng = np.random.default_rng(4)
    for k in range(22):
        x = float(rng.normal((-210.0, 150.0)[k % 2], 62.0) if k < 17 else rng.uniform(-480.0, 480.0))
        above = 5.0 + 34.0 * rng.random() ** 1.6                # the sea, at least
        z = next((float(z) for z in np.arange(300.0, 1200.0, 4.0)
                  if above < mountains.height_at(x, float(z)) < above + 30.0), None)
        if z is None:
            continue
        cabin = tp.Group()
        for geometry, material, at, turn in parts:
            part = tp.Mesh(geometry, material)
            part.position.set(*at)
            part.rotate_y(turn)
            cabin.add(part)
        cabin.position.set(x, mountains.height_at(x, z) - 0.5, z)
        cabin.rotate_y(float(rng.uniform(-0.4, 0.4)))
        scene.add(cabin)


def add_raft(scene):
    """What the shells are fired from, at the origin. Returns the mouth of its tubes."""
    wood = tp.MeshStandardMaterial(color=0x2b2119, roughness=0.9)
    raft = tp.Mesh(tp.BoxGeometry(14.0, 1.0, 5.0), wood)
    raft.position.set(0.0, 0.35, 0.0)
    scene.add(raft)
    tube = tp.CylinderGeometry(0.18, 0.18, 1.3, 12)
    for k in range(9):
        mortar = tp.Mesh(tube, wood)
        mortar.position.set(-5.6 + 1.4 * k, 1.4, 0.0)
        scene.add(mortar)
    return 0.0, 1.8, 0.0


if __name__ == "__main__":
    from demo_common import resize_handler

    if not tp.HAS_VULKAN:
        print("This threepp build has no Vulkan backend "
              "(configure with -DTHREEPP_WITH_VULKAN=ON).")
        sys.exit(0)

    PAUSE = 4.0                     # seconds of quiet before the show starts over

    canvas = tp.Canvas("threepp - fireworks", width=1280, height=800, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
    renderer.tone_mapping = tp.ToneMapping.ACESFilmic
    renderer.auto_exposure = False  # a flash must not dim the night after it
    renderer.tone_mapping_exposure = 1.0
    renderer.bloom_intensity = 0.10
    renderer.bloom_clamp = 12.0

    scene = tp.Scene()
    add_night(scene, renderer)
    mountains = add_mountains(scene)
    add_cabins(scene, mountains)
    scene.add(tp.Ocean(size=2600.0, wind_speed=3.2, wind_theta=0.9, choppiness=0.35, fetch=3e3))
    show = FireworkShow(scene, add_raft(scene), new_year())

    camera = tp.PerspectiveCamera(46.0, canvas.aspect(), 0.35, 9000)
    camera.position.set(-34.0, 5.0, -238.0)
    controls = tp.OrbitControls(camera, canvas)
    controls.target = tp.Vector3(0.0, 57.0, 0.0)
    controls.enable_damping = True
    controls.min_distance = 40.0
    controls.max_distance = 560.0
    canvas.on_window_resize(resize_handler(camera, renderer))

    clock = tp.Clock()
    began = 0.0

    def animate():
        global began
        now = clock.get_elapsed_time()
        t = now - began
        if t > show.t_end and (t > show.t_end + PAUSE or canvas.is_key_down("SPACE")):
            began, t = now, 0.0
        show.update(t)
        controls.update()
        renderer.render(scene, camera)

    print("drag = orbit, scroll = zoom, SPACE = start the show again")
    canvas.animate(animate)
