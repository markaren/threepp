"""
Ground cover by distance (threepp.ground_cover) on rolling ground, with wind. Vulkan.

Tufts of thin blades near the camera hand over to wide plain blades further off, and those to the ground's
own colour. Only the plants near the camera are held by the renderer, so the planted area can be large.
Everything is built in code.

    python ground_cover_demo.py                   # a window; drag to orbit
    python ground_cover_demo.py --shot out.png    # one frame, no window
"""

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

import threepp as tp
from threepp.ground_cover import GroundCover, blade_patch, placements

HALF = 120.0                            # m: the planted square's half side
NEAR, FAR = (14.0, 24.0), (60.0, 85.0)  # m from the camera: the hand-over, and the fade into the ground
SOIL = (0.060, 0.082, 0.026)            # linear colours
GRASS = (0.105, 0.170, 0.040)


def height(x, z):
    return 2.4 * np.sin(x / 31.0) * np.cos(z / 43.0) + 0.9 * np.sin((x + 2.0 * z) / 17.0)


def ground():
    n = 301
    g = np.linspace(-HALF, HALF, n)
    x, z = (a.ravel() for a in np.meshgrid(g, g))
    patchy = 0.82 + 0.3 * (0.5 + 0.5 * np.sin(x / 7.3 + np.sin(z / 5.1)) * np.cos(z / 8.9))
    geo = tp.BufferGeometry()
    geo.set_attribute("position", np.stack([x, height(x, z), z], 1).astype(np.float32))
    geo.set_attribute("color", (np.array(SOIL) * patchy[:, None]).astype(np.float32))
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    geo.set_index(np.stack([i, i + n, i + 1, i + 1, i + n, i + n + 1], 1).ravel().astype(np.uint32))
    geo.compute_vertex_normals()
    mat = tp.MeshStandardMaterial()
    mat.vertex_colors = True
    mat.roughness = 0.97
    mesh = tp.Mesh(geo, mat)
    mesh.receive_shadow = True
    return mesh


def tuft(seed, blades=22):
    """Thin curved blades from one root, three segments each, both faces."""
    rng = np.random.default_rng(seed)
    pos, nrm, col, idx = [], [], [], []
    for _ in range(blades):
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), 0.0, math.sin(a)])
        side = np.array([-math.sin(a), 0.0, math.cos(a)])
        foot = out * rng.uniform(0.0, 0.05)
        h, lean, w = rng.uniform(0.09, 0.2), rng.uniform(0.15, 0.7), rng.uniform(0.0035, 0.0065)
        shade = rng.uniform(0.75, 1.3)
        base = len(pos)
        for k in range(4):
            t = k / 3.0
            bend = lean * (0.4 + t)
            p = foot + out * (h * t * math.sin(bend)) + np.array([0.0, h * t * math.cos(bend * 0.7), 0.0])
            half = side * w * (1.0 - 0.85 * t)
            normal = np.array([0.0, 0.8, 0.0]) + out * 0.4
            for s in (-1.0, 1.0):
                pos.append(p + half * s)
                nrm.append(normal / np.linalg.norm(normal))
                col.append(np.array(GRASS) * shade * (0.5 + 1.1 * t))
        for k in range(3):
            q = base + 2 * k
            idx += [q, q + 1, q + 2, q + 1, q + 3, q + 2]
    geo = tp.BufferGeometry()
    geo.set_attribute("position", np.array(pos, np.float32))
    geo.set_attribute("normal", np.array(nrm, np.float32))
    geo.set_attribute("color", np.array(col, np.float32))
    geo.set_index(np.array(idx, np.uint32))
    return geo


def plant_material(side):
    mat = tp.MeshStandardMaterial()
    mat.vertex_colors = True
    mat.roughness = 0.85
    mat.side = side
    mat.translucency = 0.4
    mat.translucency_color = tp.Color(0.75, 0.9, 0.35)
    return mat


def scatter(rng, per_m2, jitter_only=False):
    """Positions over the square, with a size and a tint that vary in patches."""
    if jitter_only:                                 # one to a cell: even cover, for the far patches
        step = per_m2 ** -0.5
        g = np.arange(-HALF, HALF, step)
        x, z = (a.ravel() for a in np.meshgrid(g, g))
        x, z = x + rng.uniform(0, step, x.size), z + rng.uniform(0, step, z.size)
    else:                                           # anywhere: tufts bunch and leave gaps
        x, z = rng.uniform(-HALF, HALF, (2, int(4 * HALF * HALF * per_m2)))
    wave = np.sin(x / 7.3 + np.sin(z / 5.1)) * np.cos(z / 8.9)
    size = 1.0 + 0.3 * wave + rng.uniform(-0.18, 0.18, x.size)
    dry = np.clip(np.sin(x / 19.0) * np.sin(z / 13.0) * 2.0 - 0.6, 0.0, 1.0)[:, None]
    tint = rng.uniform(0.85, 1.15, (x.size, 1)) * (1.0 + dry * (np.array([1.6, 1.15, 0.8]) - 1.0))
    return x, z, rng.uniform(0, 2 * math.pi, x.size), size, tint.astype(np.float32)


def make_cover(scene):
    rng = np.random.default_rng(3)
    cover = GroundCover()
    sway = tp.InstanceSway(lean=0.22, flutter=0.06, flutter_hz=2.2)

    x, z, yaw, size, tint = scatter(rng, 18.0)
    near_mat = plant_material(tp.Side.Double)
    which = rng.integers(0, 4, x.size)
    for k in range(4):
        m = which == k
        at = placements(x[m], height(x[m], z[m]), z[m], yaw[m], size[m])
        cover.add(tuft(k), near_mat, at, tint[m], fade_out=NEAR, sway=sway, name=f"tuft{k}")

    x, z, yaw, size, tint = scatter(rng, 1.0, jitter_only=True)
    far_mat = plant_material(tp.Side.Front)         # blade_patch has both faces itself
    which = rng.integers(0, 4, x.size)
    for k in range(4):
        m = which == k
        at = placements(x[m], height(x[m], z[m]), z[m], yaw[m], 1.0, size[m])
        # the height of the tufts they take over from and much their cover, in fewer blades that are far wider:
        # a blade thinner than a pixel is lost
        patch = blade_patch(GRASS, tufts=18, blades=6, height=(0.1, 0.19), width=(0.05, 0.085), spread=0.08, seed=k)
        cover.add(patch, far_mat, at, tint[m], fade_in=NEAR, fade_out=FAR, shadows=False, sway=sway, name=f"far{k}")
    cover.build(scene)
    return cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", metavar="PNG")
    args = ap.parse_args()
    if not tp.HAS_VULKAN:
        sys.exit("this example needs the Vulkan renderer")

    canvas = tp.Canvas("threepp - ground cover", width=1280, height=720, headless=bool(args.shot))
    renderer = tp.VulkanRenderer(canvas)
    renderer.tone_mapping = tp.ToneMapping.AgX
    renderer.tone_mapping_exposure = 1.4
    renderer.auto_exposure = False

    scene = tp.Scene()
    scene.background = tp.Color(0.35, 0.50, 0.75)
    scene.add(tp.HemisphereLight(0xbcd2ff, 0x4a4530, 1.4))
    sun = tp.DirectionalLight(0xffe2b8, 5.0)
    sun.position.set(-60.0, 35.0, 20.0)
    sun.cast_shadow = True
    scene.add(sun)
    scene.add(ground())

    t0 = time.time()
    cover = make_cover(scene)
    print(f"built in {time.time() - t0:.1f} s: {cover.stats}")

    camera = tp.PerspectiveCamera(50.0, canvas.aspect(), 0.05, 2000.0)
    camera.position.set(0.0, float(height(0.0, 14.0)) + 1.7, 14.0)
    target = tp.Vector3(0.0, float(height(0.0, 0.0)) + 0.4, -4.0)
    camera.look_at(target)

    wind = tp.Vector2(1.0, 0.35)                    # the way it blows, over the ground (x, z)
    if args.shot:
        renderer.set_flush_frames(1)
        for i in range(48):
            scene.wind = tp.SceneWind(wind, 1.0, 3.0 + i / 60.0)
            cover.update(camera)
            renderer.render(scene, camera)
        renderer.save_frame(scene, camera, args.shot)
        print(f"written: {args.shot}")
        return

    controls = tp.OrbitControls(camera, canvas)
    controls.target.copy(target)
    controls.update()

    def frame():
        scene.wind = tp.SceneWind(wind, 1.0, time.time() - t0)
        controls.update()
        cover.update(camera)
        renderer.render(scene, camera)

    canvas.animate(frame)


if __name__ == "__main__":
    main()
