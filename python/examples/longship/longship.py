"""The scene: a longship reaching along a lee shore in a storm. play.py is the live window, film.py the film."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import threepp as tp
from threepp.utils import fetch_file

import bird
import mountains as land
import paint
import rig
import ship
import voyage
import weather

HERE = os.path.dirname(os.path.abspath(__file__))
SKY = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/overcast_soil_puresky_2k.hdr"

SUN = math.radians(-29.0)                 # world angles in xz, 0 = +x: where the sky is thin over the horizon
HEADING = math.radians(31.0)              # she goes this way, the light on her port bow
WIND_FROM = math.radians(-49.0)           # and the wind a little before her port beam
EXPOSURE = 0.47
WIND = 23.0                               # m/s: a severe gale
HAZE = 0.000035                           # 1/m: what the air takes of the light at any height
SALT = 0.0013, 52.0                       # 1/m at the water, and the height (m) over which it thins: the spray a gale
                                          # keeps in the air, which sea, shore and the foot of the sky all stand in


def deg(a):
    return math.radians(a)


class World:
    def __init__(self, renderer, spray=1_040_000, log=print, mountains=True):
        self.r, self.t, self.log = renderer, 0.0, log
        eagle = ThreadPoolExecutor(1).submit(tp.EagleBody)    # (ten seconds, while the rest is made)
        r = renderer
        r.tone_mapping = tp.ToneMapping.ACESFilmic
        r.tone_mapping_exposure = EXPOSURE
        r.set_color_grade(contrast=1.08, saturation=0.94)
        # The sun in the haze: shadows are traced near by only, for nothing stands between the far air and the light.
        r.fog_march_steps, r.fog_march_rt_range = 4, 400.0
        self.scene = scene = tp.Scene()
        scene.height_fog = tp.HeightFog(density=SALT[0], falloff=SALT[1], noise_amount=0.0)
        scene.background = scene.environment = weather.sky(fetch_file(SKY, os.path.join(HERE, "assets")), SUN)
        # The sun, low behind thin cloud: pale, and not strong.
        e = deg(8.5)
        self.sun_dir = np.array([math.cos(SUN) * math.cos(e), math.sin(e), math.sin(SUN) * math.cos(e)])
        self.sun = tp.DirectionalLight(0xffffff, 2.6)
        self.sun.color = tp.Color(1.0, 0.93, 0.85)
        self.sun.position.set(*map(float, self.sun_dir * 1000))
        self.sun.cast_shadow = True
        scene.add(self.sun)
        # The sea.
        toward = WIND_FROM + math.pi
        self.ocean = o = tp.Ocean(size=1000.0, horizon=True, wind_speed=WIND, wind_theta=toward, fetch=130_000.0)
        o.params.swell_height, o.params.swell_period = 2.6, 10.5
        o.params.swell_theta = toward - deg(38)               # the old sea, from nearer ahead
        o.material.attenuation_color = tp.Color(0.104, 0.138, 0.130)   # a grey-green winter sea
        o.wake_field.resolution, o.wake_field.patches = 1024, 1
        o.wake_field.ripple_resolution = 512
        o.wake_field.foam_life, o.wake_field.foam_thinning, o.wake_field.aeration_life = 9.0, 2.2, 8.0     # cold salt water
        scene.add(o)
        # The lee shore.
        self.land = land.load(tp) if mountains else None
        if self.land:
            scene.add(self.land)
        else:
            log("no mountains (see mountains.py): open sea all round")
        scene.set_fog_exp2(tp.Color(1, 1, 1), HAZE)
        self.ship, self.info = ship.build(log)
        scene.add(self.ship)
        self.rig = rig.Rig(self.ship, self.info["mats"])
        self.v = voyage.Voyage(o, HEADING, 5.0, toward, WIND)
        self.eagle = bird.Eagle(scene, eagle.result())
        self.wash = tp.VesselWash(o, 0, length=23.0, half_length=10.6, half_beam=2.3, mass=self.v.mass, draft=0.85, waves="thickness", size=110.0)
        self.wash.lanes = False               # (nothing lies smooth in this)
        self.wash.bow_foam = False            # (a steel ship's; hers is laid where her planking meets the water, step())
        self.spray = f = tp.ParticleField.create_spray(spray)
        f.spray.ocean = o
        f.spray.light_extent = tp.Vector3(44, 18, 44)
        f.spray.radius, f.spray.drop_growth, f.spray.shutter = 0.030, 0.18, 1 / 110
        f.billboard_repr.lit_phase_g = 0.60        # (the sun is behind thin cloud, and comes from a good part of the sky)
        scene.add(f)
        self.rig.settle(self.v.wind_in_ship(), 4.0)
        self.foam = 1.0

    def step(self, dt):
        """Everything that moves, by dt; render after it."""
        v, o = self.v, self.ocean
        v.step(dt)
        v.place(self.ship, o.hull_exclusion)
        down = np.array([0, -1.0, 0]) @ v.basis()
        # What the sail is in: the gale over the crests, and down in a trough what finds its way over the one to windward.
        lee = 0.84 + 0.21 * math.tanh(float(v.h_was.mean()) / 1.1)
        top = v.vel + np.cross(v.basis() @ np.array([-v.pitch_rate, 0.0, v.roll_rate]), v.basis() @ np.array([0, 6.0, 0]))
        last, self._top = getattr(self, "_top", top), top
        self._jerk = getattr(self, "_jerk", np.zeros(3)) * math.exp(-dt / 0.06) + (top - last) / max(dt, 1e-4) * (1 - math.exp(-dt / 0.06))
        self.rig.update(dt, v.wind_in_ship(), down, lee, self._jerk @ v.basis())
        rows, foam = v.throw(dt)
        self.spray.spray.set_sources(rows)
        self._stands(dt)
        c = v.world([0, 2.0, 2.5])
        self.spray.spray.focus = tp.Vector3(*map(float, c))
        o.clear_wake_sources()
        f = (math.sin(v.yaw), 0.0, math.cos(v.yaw))
        here = v.course()                     # (a wake lies on the water, and goes where the waves take it)
        self.wash.update(dt, (float(here[0]), float(v.pos[1]), float(here[2])), f, (float(v.through[0]), 0.0, float(v.through[2])))
        for name, p, u, a in foam:
            a = min(a, 1.2) * self.foam
            self.wash.put(name, (float(p[0]), 0.0, float(p[2])), (float(u[0]), 0.0, float(u[2])), 0.45 + 0.5 * a, foam=0.62 * min(a, 1.0), aeration=0.7 * a, turbulence=1.0 * a)
        for name, q, r, push in v.pile:
            self.wash.put(name, (float(q[0]), 0.0, float(q[2])), (0.0, 0.0, 0.0), r, push=push)
        for name, q, u, r, foam, air, stir in v.trail():
            self.wash.put(name, (float(q[0]), 0.0, float(q[2])), (float(u[0]), 0.0, float(u[2])), r, foam=foam, aeration=air, turbulence=stir)
        self.eagle.update(dt, v, self.t)
        if self.land:                         # she runs along it at a fifth of her way, or the voyage would end
            self.land.position.set(0.8 * float(v.pos[0]), 0.0, 0.8 * float(v.pos[2]))
        self.t += dt

    def _stands(self, dt):
        """What stops the spray aboard: her sail and her decks."""
        d = voyage.hull.DECK
        flat = [[[0, d, 0], [1.9, 0, 0], [0, 0, 7.0]], [[0, d + 0.3, 8.3], [0.9, 0, 0], [0, 0, 1.3]], [[0, d + 0.3, -8.3], [0.9, 0, 0], [0, 0, 1.3]]]
        p = np.concatenate([self.rig.panels(), np.array(flat, float)])
        R = self.v.basis()
        c, u, w = self.v.pos + p[:, 0] @ R.T, p[:, 1] @ R.T, p[:, 2] @ R.T
        was = getattr(self, "_stood", c)
        self._stood = c
        self.spray.spray.set_panels(np.concatenate([c, u, w, (c - was) / max(dt, 1e-4)], 1).astype(np.float32))

    def render(self, camera):
        self.r.sim_time = self.t
        self.r.render(self.scene, camera)
