"""The same scene path traced by the Vulkan renderer (sunflower_field.py --renderer vulkan).

What the GL picture builds up from many frames is here in the trace itself: the sky's light with its
occlusion and bounces, the sun as a disc, a thin lens, and light coming through leaves and petals.
"""

import math
import time

import numpy as np

import threepp as tp


class VulkanStudio:
    env_intensity = 1.0  # the sky map is the sky light
    haze = 0.0  # the trace lights its fog, over the sky too, and pales it: the far belts carry their own haze

    def __init__(self, width, height, sun_dir, fov=32.0):
        if not tp.HAS_VULKAN:
            raise SystemExit("threepp was built without Vulkan")
        self.canvas = tp.Canvas("sunflowers", width=640, height=360, headless=True)
        self.r = tp.VulkanRenderer(self.canvas)
        if not self.r.ray_tracing:
            raise SystemExit("this needs a GPU that traces rays")
        self.r.tone_mapping = tp.ToneMapping.Neutral
        self.r.tone_mapping_exposure = 1.0
        self.r.auto_exposure = False
        # traced shade is deeper than GL's, so the midtones are lifted and the contrast left alone
        self.r.set_color_grade(gamma=tp.Vector3(1.08, 1.08, 1.08), saturation=1.02, contrast=1.04)
        self.r.env_sun_policy = "off"
        self.r.virtualized_geometry = False  # it thins leaves and petals
        self.r.sun_angular_radius = 0.5
        self.width, self.height = width, height
        self.scene = tp.Scene()
        self.camera = tp.PerspectiveCamera(fov, width / height, 0.05, 3000.0)
        self.sun = tp.DirectionalLight(tp.Color(1.0, 0.92, 0.79), 4.2)
        self.sun.position.set(*[float(v) * 60.0 for v in sun_dir])
        self.sun.cast_shadow = True
        self.scene.add(self.sun)

    def frame_shot(self, cfg, eye):
        self.camera.fov = cfg["fov"]
        self.camera.update_projection_matrix()

    def glow_only(self, meshes):
        """The haze in a far mesh's emissive is what is seen, not a lamp."""
        for mesh in meshes:
            self.r.set_emissive_casts_light(mesh, False)

    def let_light_through(self, mats):
        """Thin parts pass light, where GL can only glow faintly."""
        for key, share, colour in (("petal", 0.45, (1.0, 0.86, 0.45)), ("leaf", 0.40, (0.85, 1.0, 0.30)),
                                   ("oldleaf", 0.35, (1.0, 0.85, 0.30))):
            m = mats[key]
            m.translucency = share
            m.translucency_color = tp.Color(*colour)
            m.emissive_map = None
            m.emissive = tp.Color(0.0, 0.0, 0.0)
            m.needs_update()
        # the florets shade one another for real here, and the head's centre would go black
        for key, gain in (("floret", 1.45), ("disk", 1.25)):
            mats[key].color = tp.Color(gain, gain, gain)
            mats[key].needs_update()

    def render(self, eye, look, samples=256, aperture=0.0, focus=None):
        eye, look = np.asarray(eye, float), np.asarray(look, float)
        self.camera.position.set(*eye)
        self.camera.look_at(tp.Vector3(*look))
        focus = focus or float(np.linalg.norm(look - eye))
        if aperture > 0:
            # the engine sizes the lens from an f-number on the camera's own focal length
            film = self.camera.film_gauge / max(self.width / self.height, 1.0) / 1000.0
            focal = 0.5 * film / math.tan(math.radians(self.camera.fov) / 2)
            self.r.depth_of_field = True
            self.r.set_camera_exposure(aperture=focal / (2.0 * aperture))
            self.r.focus_distance = focus
        self.r.sim_time = 0.0
        t0 = time.time()
        self.r.path_trace_begin(samples_per_frame=4, max_bounces=5, firefly_clamp=12.0,
                                width=self.width, height=self.height)
        frames, first = 0, None
        while self.r.path_trace_samples < samples:
            self.r.render(self.scene, self.camera)
            frames += 1
            if first is None:
                first = time.time()
                print(f"first frame after {first - t0:.1f} s")
            if time.time() - t0 > 900:
                print(f"stopped at {self.r.path_trace_samples} samples")
                break
        image = self.r.path_trace_read_rgb()
        print(f"{self.r.path_trace_samples} samples in {time.time() - first:.1f} s over {frames} renders")
        self.r.path_trace_stop()
        return image

    def close(self):
        self.canvas.close()  # nothing left on the GPU when the process ends
