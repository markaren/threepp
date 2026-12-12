"""The chameleon, live, on the OpenGL renderer. Its eyes follow the mouse.

    python play.py                     # window
    python play.py --selftest          # no window: runs the same loop, saves out/play.png, prints the frame time

Move the mouse   both eyes (and some of the head) follow it; leave it still and each eye wanders off on its own
Drag / wheel     orbit and zoom
W / S            walk forward / back
C                change colour: calm, fire, blue, dark
A                ambient occlusion on / off
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))            # python/ (threepp)
import threepp as tp  # noqa: E402

import rig  # noqa: E402
import skin  # noqa: E402
from chameleon import Chameleon  # noqa: E402
from life import Life, pace  # noqa: E402
from stage import Stage, branch  # noqa: E402

MOODS = list(skin.MOODS)
FAR = (-2.5, 1.5)                     # how far it may walk, in strides: past that are the leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--size", default="1600x900")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    canvas = tp.Canvas("threepp - chameleon", width=w, height=h, headless=a.selftest)
    r = tp.GLRenderer(canvas)
    r.shadow_map_enabled = True
    r.tone_mapping = tp.ToneMapping.ACESFilmic
    scene = tp.Scene()
    stage = Stage(scene, shadow=2048)
    stage.lights[2][0].cast_shadow = False            # the sky light: ambient occlusion does its job here
    stage.lights[2][0].intensity *= 0.6
    c = Chameleon(scene)
    life = Life()
    cam = tp.PerspectiveCamera(30, canvas.aspect(), 0.1, 200)
    cam.position.set(2.9, 1.5, 7.6)
    controls = tp.OrbitControls(cam, canvas)
    controls.enable_damping = True
    controls.min_distance, controls.max_distance = 2.2, 16.0
    controls.target = tp.Vector3(0.1, 0.70, 0.0)
    fw, fh = r.size()
    composer = tp.EffectComposer(r, samples=4)
    composer.add_pass(tp.RenderPass(scene, cam))
    ao = tp.GTAOPass(scene, cam, fw, fh)
    ao.update_gtao_material(radius=0.22, thickness=0.6)
    composer.add_pass(ao)

    def resized(nw, nh):
        cam.aspect = nw / max(nh, 1)
        cam.update_projection_matrix()
        r.set_size(nw, nh)
        composer.set_size(nw, nh)

    canvas.on_window_resize(resized)
    s = dict(t=0.0, cycle=0.0, speed=0.0, mouse=None, moved=-9.0, gaze=np.array([[18.0, 2.0], [18.0, 2.0]]), look=np.zeros(2),
             pull=0.0, mood=0, old=0, turned=-9.0, x=0.0)
    held = set()

    def pressed(k):
        down = canvas.is_key_down(k)
        fresh = down and k not in held
        (held.add if down else held.discard)(k)
        return fresh

    def frame(dt, force=None):
        dt = min(dt, 0.05)
        s["t"] += dt
        t = s["t"]
        way = force["walk"] if force else float(canvas.is_key_down("W")) - float(canvas.is_key_down("S"))
        if (way > 0 and s["cycle"] > FAR[1]) or (way < 0 and s["cycle"] < FAR[0]):
            way = 0.0
        s["speed"] += (way - s["speed"]) * (1 - math.exp(-2.2 * dt))
        going = min(abs(s["speed"]), 1.0)
        s["cycle"] += s["speed"] * dt * 0.30 * pace(t)
        if way == 0.0:                                # finish the step it is in, rather than stop with a foot in the air
            s["cycle"] += (math.ceil(s["cycle"] * 2 - 0.12) / 2 - s["cycle"]) * (1 - math.exp(-1.6 * dt)) * (1 - going)

        # where the mouse is, as a point in the air between the camera and the animal
        size = canvas.size()
        sw, sh = (size.width, size.height) if hasattr(size, "width") else (size[0], size[1])
        m = canvas.mouse_position()
        m = (float(m.x), float(m.y)) if hasattr(m, "x") else (float(m[0]), float(m[1]))
        if force:
            m = force["mouse"]
        if s["mouse"] is not None and math.hypot(m[0] - s["mouse"][0], m[1] - s["mouse"][1]) > 2:
            s["moved"] = t
        s["mouse"] = m
        p = np.array([cam.position.x, cam.position.y, cam.position.z])
        q = np.array([controls.target.x, controls.target.y, controls.target.z])
        fwd = rig.unit(q - p)
        right = rig.unit(np.cross(fwd, (0, 1, 0)))
        up = np.cross(right, fwd)
        k = math.tan(math.radians(cam.fov) / 2)
        ray = fwd + right * k * (sw / sh) * (2 * m[0] / sw - 1) + up * k * (1 - 2 * m[1] / sh)
        point = p + ray * max(np.linalg.norm(q - p) - 2.0, 0.8)
        follow = t - s["moved"] < 2.5
        s["pull"] += (float(follow) - s["pull"]) * (1 - math.exp(-3.0 * dt))
        wander = np.array([e.at(t) for e in life.eyes])
        if c.frames is not None:
            want = np.array(c.gaze_at(point)) if follow else wander
            s["gaze"] += (want - s["gaze"]) * (1 - math.exp(-(16.0 if follow else 22.0) * dt))
            d = c.frames[rig.N_SPINE - 2][0].T @ (point - c.frames[rig.HEAD][1])
            aim = np.array([np.clip(np.degrees(np.arctan2(d[2], max(d[0], 0.2))), -60, 60) * 0.42,
                            np.clip(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2]))), -35, 35) * 0.45]) * s["pull"]
            s["look"] += (aim - s["look"]) * (1 - math.exp(-2.2 * dt))
        pose = life.pose(t, s["cycle"], going, look=s["look"] if s["pull"] > 0.02 else None, gaze=tuple(map(tuple, s["gaze"])))
        c.pose(pose, branch)

        if (force or {}).get("turn") or (not force and pressed("C")):
            s["old"], s["mood"], s["turned"] = s["mood"], (s["mood"] + 1) % len(MOODS), t
        if t - s["turned"] < 3.4:
            c.skin.wave(MOODS[s["old"]], MOODS[s["mood"]], min((t - s["turned"]) / 3.2, 1.0))
        if not force and pressed("A"):
            ao.enabled = not ao.enabled

        # the camera rides along
        x = rig.STRIDE * s["cycle"]
        dx, s["x"] = x - s["x"], x
        cam.position.x += dx
        controls.target = tp.Vector3(q[0] + dx, q[1], q[2])
        controls.update()
        stage.light((x + 0.1, 0.6, 0.0), 3.9)
        composer.render(dt)

    if a.selftest:
        (HERE / "out").mkdir(exist_ok=True)
        times = []
        for i in range(150):
            began = time.perf_counter()
            frame(1 / 60, dict(walk=1.0 if 30 < i < 110 else 0.0, mouse=(w * (0.2 + 0.004 * i), h * 0.35), turn=i == 40))
            r.read_pixels()                           # waits for the picture
            times.append(time.perf_counter() - began)
            if i == 60:
                cpu = time.perf_counter()
                for _ in range(20):
                    c.pose(life.pose(s["t"], s["cycle"], 1.0), branch)
                cpu = (time.perf_counter() - cpu) / 20
        r.save_frame(str(HERE / "out" / "play.png"))
        print(f"median frame {1000 * np.median(times[30:]):.1f} ms at {w}x{h} (with a read-back, held to the display's rate); posing {1000 * cpu:.1f} ms of it; quickest tenth {1000 * np.quantile(times[30:], 0.1):.1f} ms")
        return
    clock = tp.Clock()
    canvas.animate(lambda: frame(clock.get_delta()))


if __name__ == "__main__":
    main()
