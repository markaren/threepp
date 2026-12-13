"""threepp.ui: a panel of controls, a plot, a tag that follows an object, and a readout.

    python ui_panel.py                # interactive (--vulkan for the deferred renderer)
    python ui_panel.py --shot out.png

The controls are bound to attributes: they show what the object has, every frame, and
write what you choose. Dragging a slider does not turn the camera. The panel is moved by its
title, resized by its edges and folded by a double click on the title.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp as tp

STYLE = """
#readout { position: absolute; left: 24px; bottom: 20px; display: flex; align-items: baseline; gap: 8px; color: white }
#readout > h1 { font-size: 34px }
.tag { padding: 4px 10px; border-radius: 4px; background: var(--surface); translate: -50% -100%; white-space: nowrap }
"""


class Spinner:
    speed = 0.6
    paused = False
    angle = 0.0
    time = 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shot", help="write one picture and exit")
    parser.add_argument("--vulkan", action="store_true")
    args = parser.parse_args()

    canvas = tp.Canvas("threepp.ui", width=1280, height=720, headless=bool(args.shot))
    renderer = (tp.VulkanRenderer if args.vulkan else tp.GLRenderer)(canvas)

    scene = tp.Scene()
    scene.background = tp.Color(0x8c98a4)
    camera = tp.PerspectiveCamera(45, canvas.aspect(), 0.1, 100)
    camera.position.set(0, 1.2, 6)
    controls = tp.OrbitControls(camera, canvas)
    scene.add(tp.HemisphereLight(0xffffff, 0x5a5048, 1.4))
    sun = tp.DirectionalLight(0xffffff, 2.5)
    sun.position.set(3, 5, 4)
    scene.add(sun)
    material = tp.MeshStandardMaterial()
    material.color = tp.Color(0xd9632a)
    material.roughness = 0.35
    material.metalness = 0.1
    knot = tp.Mesh(tp.TorusKnotGeometry(1, 0.34, 220, 32), material)
    scene.add(knot)

    spinner = Spinner()
    ui = tp.ui.Document(canvas)
    ui.add_style_sheet(STYLE)

    panel = ui.add(tp.ui.Panel("Knot", movable=True, collapsible=True, resizable=True))
    look = panel.section("Material")
    changed = lambda _: tp.flush_material(renderer, material)
    look.color("Colour", material, "color", on_change=changed)
    look.slider("Roughness", material, "roughness", 0, 1, on_change=changed)
    look.slider("Metalness", material, "metalness", 0, 1, on_change=changed)
    motion = panel.section("Motion")
    motion.slider("Speed", spinner, "speed", 0, 3)
    motion.checkbox("Paused", spinner, "paused")
    plot = motion.plot("Height of the marked point", x_label="time [s]", window=8).set_style("height: 170px")
    plot.plot.set_y_limits(-1.4, 1.4)
    height = plot.add_series()
    panel.slider("Sun", sun, "intensity", 0, 6)
    panel.button("Reset the view", lambda: (camera.position.set(0, 1.2, 6), controls.update()))

    ui.load('<div id="readout"><h1 id="turn">0°</h1><span>turned</span></div>')
    tag = ui.add(tp.ui.Label("follows the knot")).add_class("tag")
    ui.anchor(tag, knot, camera, offset=tp.Vector3(0, 1.5, 0))

    def frame(dt):
        if not spinner.paused:
            spinner.angle += dt * spinner.speed
        knot.rotation.y = spinner.angle
        spinner.time += dt
        height.add(spinner.time, math.sin(2 * spinner.angle))
        ui.find("turn").text = f"{math.degrees(spinner.angle) % 360:.0f}°"
        camera.aspect = canvas.aspect()
        camera.update_projection_matrix()
        renderer.render(scene, camera)
        ui.render(renderer, dt if args.shot else None)

    if args.shot:
        picture = []

        def shot():
            frame(1 / 60)
            picture[:] = [renderer.read_pixels()]

        for _ in range(60):
            canvas.animate_once(shot)
        from PIL import Image
        Image.fromarray(picture[0]).save(args.shot)
        print("wrote", args.shot)
        return

    canvas.on_window_resize(lambda w, h: renderer.set_size(w, h))
    clock = tp.Clock()
    canvas.animate(lambda: frame(clock.get_delta()))


if __name__ == "__main__":
    main()
