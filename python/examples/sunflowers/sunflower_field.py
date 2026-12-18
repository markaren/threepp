"""Sunflowers in a field, everything built from code, drawn with the GL or the Vulkan renderer.

    python sunflower_field.py --shot field --out field.png    # also: close, wide
    python sunflower_field.py --renderer vulkan --shot field  # path traced (needs a ray tracing GPU)
    python sunflower_field.py --shot close --samples 1        # a quick look: hard shadows, no lens blur
    python sunflower_field.py --shot plant                    # two plants alone (also: head)

On GL a picture is the average of --samples frames, each with the eye moved over the lens and the sun and the
sky light moved over theirs: soft shadows, the sky's occlusion and depth of field out of the renderer as it is.
On Vulkan the path tracer does all of that itself, and lets light through the leaves (sf_vulkan.py).
Textures and the sky are made once and kept in the temp folder. Needs numpy and Pillow.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import threepp as tp

import sf_bee
import sf_field as field
import sf_plant as sp
import sf_sky as sky
import sf_textures as tx
import sf_vulkan

SUN_DIR = np.array([-0.74, 0.50, 0.45])
SUN_DIR = SUN_DIR / np.linalg.norm(SUN_DIR)
HEAD_YAW = field.HEAD_YAW  # the heads look toward the sun's side


def texture(img, srgb=True, aniso=12):
    t = tp.data_texture(img, srgb=srgb)
    t.generate_mipmaps = True  # a data texture has none by default, and fine detail then crawls
    t.anisotropy = aniso
    return t


def materials():
    leaf_a, leaf_n, leaf_r = tx.cached(tx.leaf_maps, 1024, 3, 0.0)
    old_a, old_n, old_r = tx.cached(tx.leaf_maps, 1024, 8, 1.0)
    pet_a, pet_n = tx.cached(tx.petal_maps)
    stem_a, stem_n = tx.cached(tx.stem_maps)

    def standard(name, **kw):
        m = tp.MeshStandardMaterial()
        m.name = name
        m.vertex_colors = True
        m.side = tp.Side.Double
        for k, v in kw.items():
            setattr(m, k, v)
        return m

    mats = {}
    t = texture(pet_a)
    mats["petal"] = standard("petal", map=t, normal_map=texture(pet_n, False), roughness=0.62,
                             emissive_map=t, emissive=tp.Color(0.11, 0.075, 0.02))
    mats["floret"] = standard("floret", roughness=0.78)
    mats["disk"] = standard("disk", map=texture(tx.to_u8(sp.disk_texture() / 255.0)), roughness=0.85)
    mats["green"] = standard("green", map=texture(stem_a), normal_map=texture(stem_n, False), roughness=0.72)
    for key, a, n, r in (("leaf", leaf_a, leaf_n, leaf_r), ("oldleaf", old_a, old_n, old_r)):
        t = texture(a)
        mats[key] = standard(key, map=t, normal_map=texture(n, False), roughness_map=texture(r, False),
                             roughness=1.0, emissive_map=t, emissive=tp.Color(0.05, 0.075, 0.015), alpha_test=0.5)
    return mats


def geometry(arrays):
    pos, nrm, uv, col, idx = arrays
    g = tp.BufferGeometry()
    g.set_attribute("position", pos)
    g.set_attribute("normal", nrm)
    g.set_attribute("uv", uv)
    g.set_attribute("color", col)
    g.set_index(idx.ravel())
    return g


def geometries(parts):
    out = {}
    for key, mesh in parts.items():
        a = mesh.arrays()
        if a is not None:
            out[key] = geometry(a)
    return out


# ── one plant on its own, for looking at ─────────────────────────────────────


def add_plant(scene, mats, parts, pos, yaw=0.0, shadows=True):
    g = tp.Group()
    for key, geo in geometries(parts).items():
        m = tp.Mesh(geo, mats[key])
        m.cast_shadow = shadows
        m.receive_shadow = shadows
        g.add(m)
    g.position.set(*pos)
    g.rotation.y = yaw
    scene.add(g)
    return g


class Studio:
    """GL: lights, camera and the sample loop."""

    env_intensity = 0.25  # the sky map only adds sheen: the sky light is the moving directional one
    haze = 0.0019  # fog density per metre

    def __init__(self, width, height, fov=32.0):
        self.canvas = tp.Canvas("sunflowers", width=640, height=360, headless=True)
        self.r = tp.GLRenderer(self.canvas)
        self.r.set_size(width, height)
        self.r.shadow_map_enabled = True
        self.r.tone_mapping = tp.ToneMapping.Neutral
        self.r.tone_mapping_exposure = 1.0
        self.r.env_sun_policy = "off"
        self.width, self.height = width, height
        self.scene = tp.Scene()
        self.camera = tp.PerspectiveCamera(fov, width / height, 0.05, 3000.0)

        self.sun = tp.DirectionalLight(tp.Color(1.0, 0.92, 0.79), 4.2)
        self.sun.cast_shadow = True
        self.sun.shadow.map_size.set(4096, 4096)
        self.scene.add(self.sun)
        # the sky's light, one direction a sample: averaged, it is soft light with its own shadows
        self.skylight = tp.DirectionalLight(tp.Color(0.55, 0.70, 1.0), 1.15)
        self.skylight.cast_shadow = True
        self.skylight.shadow.map_size.set(2048, 2048)
        self.scene.add(self.skylight)
        self.bounce = tp.HemisphereLight(tp.Color(0.60, 0.72, 0.95), tp.Color(0.62, 0.46, 0.22), 0.55)
        self.scene.add(self.bounce)

        self.composer = tp.EffectComposer(self.r, samples=4)
        self.composer.render_to_screen = False
        self.composer.add_pass(tp.RenderPass(self.scene, self.camera))
        self.output = tp.OutputPass()
        self.output.set_color_grade(saturation=1.04, contrast=1.08)
        self.composer.add_pass(self.output)
        self.composer.set_size(width, height)
        self.shadow_centre = np.array([0.0, 0.8, -4.0])
        self.shadow_half = 9.0

    def frame_shot(self, cfg, eye):
        self.camera.fov = cfg["fov"]
        self.camera.update_projection_matrix()
        self.sun.shadow.map_size.set(8192, 8192)
        self.skylight.shadow.map_size.set(4096, 4096)
        ahead, self.shadow_half = cfg["shadows"]
        self.shadow_centre = np.array([eye[0], 1.0, eye[2] - ahead])

    def close(self):
        pass

    def _place(self, light, direction, centre, half):
        d = direction / np.linalg.norm(direction)
        texel = 2.0 * half / light.shadow.map_size.x  # m: the biases follow it, or the map shadows its own surface
        light.shadow.normal_bias = 2.2 * texel
        light.shadow.bias = -2.5 * texel / 500.0  # the shadow camera is 500 m deep
        light.position.set(*(centre + d * 60.0))
        light.get_target().position.set(*centre)
        light.get_target().update_matrix_world()
        light.set_shadow_frustum(-half, half, half, -half)

    def render(self, eye, look, samples=1, aperture=0.0, focus=None):
        eye, look = np.asarray(eye, float), np.asarray(look, float)
        fwd = look - eye
        focus = focus or np.linalg.norm(fwd)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        # GL's soft shadow filter is a fixed dither per pixel, which no number of samples averages out. With
        # many samples the moving lights make the soft edges, so it is switched off.
        for light, soft in ((self.sun, 2.0), (self.skylight, 3.0)):
            light.shadow.radius = soft if samples < 8 else 0.0
        rng = np.random.default_rng(1)
        lens_turn = rng.permutation(samples)  # which lens point goes with which sky direction
        total = np.zeros((self.height, self.width, 3), np.float64)
        lut = (np.arange(256) / 255.0)
        lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
        started = None
        side = np.cross(SUN_DIR, [0, 1, 0])
        side /= np.linalg.norm(side)
        vert = np.cross(side, SUN_DIR)
        for i in range(samples):
            if samples > 1:
                a = i * sp.GOLDEN
                rad = math.sqrt((lens_turn[i] + 0.5) / samples)
                a = lens_turn[i] * sp.GOLDEN
                offset = right * (rad * math.cos(a) * aperture) + up * (rad * math.sin(a) * aperture)
                j = rng.uniform(-0.5, 0.5, 2)
                sun = SUN_DIR + (side * rng.normal() + vert * rng.normal()) * 0.008
                u = (i + 0.5) / samples
                el = math.asin(math.sqrt(u * 0.96 + 0.04))
                az = i * sp.GOLDEN * 1.0 + 1.7
                sky = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
            else:
                offset = np.zeros(3)
                j = np.zeros(2)
                sun = SUN_DIR
                sky = np.array([0.25, 1.0, 0.2])
            self.camera.position.set(*(eye + offset))
            self.camera.look_at(tp.Vector3(*(eye + offset + fwd)))
            # shift the frustum so the focus plane stays put while the eye moves over the lens
            px_per_m = self.height / (2 * focus * math.tan(math.radians(self.camera.fov) / 2))
            self.camera.set_view_offset(self.width, self.height, -float(offset @ right) * px_per_m + j[0],
                                        float(offset @ up) * px_per_m + j[1], self.width, self.height)
            self._place(self.sun, sun, self.shadow_centre, self.shadow_half)
            self._place(self.skylight, sky, self.shadow_centre, self.shadow_half)
            self.composer.render()
            img = self.composer.read_pixels(self.r)
            total += lut[img]
            if started is None:
                started = time.time()  # the first frame pays for shaders and uploads
        if samples > 1:
            print(f"{(time.time() - started) / (samples - 1):.2f} s a sample")
        total /= samples
        return (tx.lin_to_srgb(total) * 255 + 0.5).astype(np.uint8)


# hero plants (x, z, -, variant, yaw, scale), and each shot's eye, look, lens radius (m), focus distance, fov and
# the square the sun's shadows cover (centre's distance ahead, half side)
HEROES = [(0.50, -1.62, 0, 3, -0.46, 1.0), (-0.95, -2.65, 0, 1, -0.66, 1.02), (0.02, -3.90, 0, 5, -0.34, 1.07)]
SHOTS = {
    "field": dict(eye=(0.0, 2.02, 0.0), look=(0.0, 1.60, -5.0), aperture=0.010, focus=1.9, fov=32.0,
                  shadows=(14.0, 20.0)),
    "close": dict(eye=(0.50, 1.73, -0.84), look=(0.40, 1.655, -1.56), aperture=0.008, focus=0.70, fov=32.0,
                  shadows=(3.0, 5.0), bee=True),
    "wide": dict(eye=(0.0, 4.6, 2.5), look=(0.0, 1.2, -13.0), aperture=0.006, focus=12.0, fov=36.0,
                 shadows=(17.0, 24.0)),
}


def field_shot(studio, mats, name, samples):
    cfg = SHOTS[name]
    eye, look = np.array(cfg["eye"]), np.array(cfg["look"])
    scene = studio.scene
    t0 = time.time()
    env = tp.float_texture(tx.cached(sky.sky_image, tuple(float(v) for v in SUN_DIR)))
    scene.background = env
    scene.environment = env
    scene.environment_intensity = studio.env_intensity
    air = sky.HORIZON * 0.9
    if studio.haze:
        scene.set_fog_exp2(tp.Color(*[float(v) for v in air]), studio.haze)
    print(f"sky {time.time() - t0:.1f} s")
    soil, height = field.soil_material()
    field.ground(scene, soil, height, eye)
    field.litter(scene, mats, soil, eye)
    print(f"ground {time.time() - t0:.1f} s")
    crop = field.Field(scene, mats, eye, look, HEROES)
    belts = field.tree_line(scene, eye, air=None if studio.haze else air)
    if not studio.haze:
        studio.glow_only(belts)
    if cfg.get("bee"):
        sf_bee.add(scene, field.hero_head(HEROES[0]))
    print(f"crop {time.time() - t0:.1f} s: plants by level {crop.counts}")
    studio.frame_shot(cfg, eye)
    return studio.render(eye, look, samples, cfg["aperture"], cfg.get("focus"))


def save(path, img):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(img).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", default="field", help="field, close, wide, plant or head")
    ap.add_argument("--out", default="sunflowers.png")
    ap.add_argument("--samples", type=int, help="GL: frames to average (96). Vulkan: paths a pixel (256)")
    ap.add_argument("--renderer", choices=("gl", "vulkan"), default="gl")
    ap.add_argument("--size", default="1920x1080")
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.split("x"))
    t0 = time.time()
    vulkan = args.renderer == "vulkan"
    if vulkan and args.shot not in SHOTS:
        raise SystemExit("the Vulkan path draws field, close and wide")
    studio = sf_vulkan.VulkanStudio(w, h, SUN_DIR) if vulkan else Studio(w, h)
    mats = materials()
    if vulkan:
        studio.let_light_through(mats)
    args.samples = args.samples or (256 if vulkan else 96)
    print(f"materials {time.time() - t0:.1f} s")

    if args.shot in ("plant", "head"):
        studio.scene.background = tp.Color(0.16, 0.30, 0.55)
        for seed, x, z in ((4, -0.32, 0.0), (7, 0.45, -0.35)):
            parts, C, n = sp.plant(seed, lod=0, height=1.55 + 0.05 * (seed % 3))
            add_plant(studio.scene, mats, parts, (x, 0, z), HEAD_YAW)
        ground = tp.Mesh(tp.PlaneGeometry(20, 20), tp.MeshStandardMaterial())
        ground.material.color = tp.Color(0.12, 0.08, 0.05)
        ground.rotate_x(-math.pi / 2)
        ground.receive_shadow = True
        studio.scene.add(ground)
        studio.shadow_centre = np.array([0.0, 1.0, 0.0])
        studio.shadow_half = 2.0
        if args.shot == "plant":
            img = studio.render((0.3, 1.45, 2.9), (0.05, 1.0, 0.0), args.samples, 0.012)
        else:
            img = studio.render((-0.45, 1.66, 0.85), (-0.30, 1.56, 0.05), args.samples, 0.006)
    elif args.shot in SHOTS:
        img = field_shot(studio, mats, args.shot, args.samples)
    else:
        raise SystemExit("unknown shot")
    save(args.out, img)
    print(f"{args.out} in {time.time() - t0:.1f} s")
    studio.close()


if __name__ == "__main__":
    main()
