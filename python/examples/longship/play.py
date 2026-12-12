"""The longship, live, on the Vulkan renderer. The camera sails along with her.

    python play.py                     # window
    python play.py --size 2560x1440
    python play.py --selftest          # no window: runs the same loop through every view, saves out/play_*.png

Drag / wheel     orbit and zoom (it never goes under the water)
1 .. 5           views: to windward, off her lee bow, the light behind her, from the air, astern
6                at the helm (drag does nothing there)
Space            hold the sea still
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))            # python/ (threepp)
import numpy as np  # noqa: E402

import threepp as tp  # noqa: E402
from longship import World  # noqa: E402

# Where the eye is and what it looks at, level with the sea and going with her: to port, up, ahead (m); and the lens.
VIEWS = {"1": ((24, 5.0, 10), (-4, 4.5, 0), 40), "2": ((-11, 3.6, 22), (0, 4.0, 4), 44), "3": ((-27, 4.8, -8), (4, 4.5, 3), 38),
         "4": ((46, 22, -26), (-6, 2, 8), 38), "5": ((9, 6.5, -27), (-2, 3.5, 6), 42)}
HELM = ((1.3, 3.3, -9.2), (-0.4, 2.4, 6.0), 62)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--size", default="1920x1080")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    canvas = tp.Canvas("threepp - longship", width=w, height=h, vsync=False, headless=a.selftest)
    r = tp.VulkanRenderer(canvas)
    r.set_flush_frames(1)
    world = World(r)
    cam = tp.PerspectiveCamera(40, canvas.aspect(), 0.1, 60000)
    controls = tp.OrbitControls(cam, canvas)
    controls.enable_damping = True
    controls.enable_pan = False
    controls.min_distance, controls.max_distance = 4.0, 260.0
    v = world.v
    s = dict(helm=False, at=v.pos.copy(), dt=1 / 60, held=set(), still=False, shown=0.0, frames=0, lift=0.0)

    def resized(nw, nh):
        cam.aspect = nw / max(nh, 1)
        cam.update_projection_matrix()
        r.set_size(nw, nh)

    canvas.on_window_resize(resized)

    def lens(f):
        cam.fov = f
        cam.update_projection_matrix()

    def view(key):
        s["helm"] = key == "6"
        controls.enabled = not s["helm"]
        if s["helm"]:
            lens(HELM[2])
            return
        eye, aim, f = VIEWS[key]
        port, ahead = np.array([math.cos(v.yaw), 0, -math.sin(v.yaw)]), np.array([math.sin(v.yaw), 0, math.cos(v.yaw)])
        base = np.array([v.pos[0], 0, v.pos[2]])
        put = lambda p: base + port * p[0] + np.array([0, p[1], 0]) + ahead * p[2]
        cam.position.set(*map(float, put(eye)))
        controls.target = tp.Vector3(*map(float, put(aim)))
        s["lift"] = 0.0
        lens(f)
        controls.update()

    def pressed(key):
        down = canvas.is_key_down(key)
        fresh = down and key not in s["held"]
        (s["held"].add if down else s["held"].discard)(key)
        return fresh

    def frame(dt):
        for key in "123456":
            if pressed(key):
                view(key)
        if pressed("SPACE"):
            s["still"] = not s["still"]
        # Her step is steadier than the clock's: a late frame is made up over the next few.
        s["dt"] += 0.1 * (min(max(dt, 1 / 240), 1 / 24) - s["dt"])
        if not s["still"]:
            n = 1 if s["dt"] < 1 / 45 else 2
            for _ in range(n):
                world.step(s["dt"] / n)
        if s["helm"]:
            cam.position.set(*map(float, v.world(list(HELM[0]))))
            cam.up = tp.Vector3(*map(float, v.basis()[:, 1] * 0.6 + np.array([0, 0.4, 0])))
            cam.look_at(tp.Vector3(*map(float, v.world(list(HELM[1])))))
        else:
            cam.up = tp.Vector3(0, 1, 0)
            move = v.pos - s["at"]
            cam.position.x, cam.position.z = cam.position.x + float(move[0]), cam.position.z + float(move[2])
            t = controls.target
            controls.target = tp.Vector3(t.x + float(move[0]), t.y, t.z + float(move[2]))
            # Over the crests: lifted as one is coming, let down behind it.
            cam.position.y -= s["lift"]
            controls.update()
            sea = world.ocean.sample_heights(np.array([cam.position.x], np.float32), np.array([cam.position.z], np.float32))
            want = max(float(np.asarray(sea).ravel()[0]) + 1.3 - cam.position.y, 0.0)
            s["lift"] += (want - s["lift"]) * (1 - math.exp(-dt / (0.10 if want > s["lift"] else 0.7)))
            cam.position.y += s["lift"]
        s["at"] = v.pos.copy()
        world.render(cam)
        s["frames"] += 1
        s["shown"] += dt
        if s["shown"] > 1.0 and not a.selftest:
            print(f"\r{s['frames'] / s['shown']:5.1f} frames a second   GPU {dict(r.frame_timings)['gpu_total_ms']:5.1f} ms   {r.spray_parcels(world.spray):6d} parcels of spray   ", end="", flush=True)
            s["shown"], s["frames"] = 0.0, 0

    view("1")
    if a.selftest:
        out = os.path.join(HERE, "out")
        os.makedirs(out, exist_ok=True)
        for _ in range(420):
            frame(1 / 60)
        for key in "123456":
            view(key)
            took = []
            for _ in range(90):
                t = time.perf_counter()
                frame(1 / 60)
                took.append(time.perf_counter() - t)
            r.save_frame(world.scene, cam, os.path.join(out, f"play_{key}.png"))
            print(f"view {key}: {1e3 * np.median(took):.1f} ms a frame, GPU {dict(r.frame_timings)['gpu_total_ms']:.1f} ms")
        canvas.close()
        return
    clock = tp.Clock()
    canvas.animate(lambda: frame(clock.get_delta()))


if __name__ == "__main__":
    main()
