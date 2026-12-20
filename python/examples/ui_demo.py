"""In-window UI with threepp.ui: sliders/buttons that drive the scene live.

    python ui_demo.py            # GLRenderer
    python ui_demo.py --vulkan   # VulkanRenderer (deferred RasterFirst)

A torus knot you can orbit, with a control panel: tweak the material,
toggle spin/wireframe, reset the view. Drag the 3D view to orbit; the panel
captures the mouse while you're over it. Needs a display.

The controls are made once and bound to the material and to a dict: they show
the value every frame and write what you choose. The UI code is the same on both
backends. On Vulkan the overlay is recorded into the deferred frame after the
scene, and a material edit is pushed to the GPU with mat.needs_update().
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threepp as tp
from demo_common import resize_handler

VULKAN = "--vulkan" in sys.argv

if VULKAN and not tp.HAS_VULKAN:
    print("This build has no Vulkan backend (configure -DTHREEPP_WITH_VULKAN=ON).")
    sys.exit(0)

if VULKAN:
    canvas = tp.Canvas("threepp - Vulkan + threepp.ui", width=1000, height=700, vsync=False)
    renderer = tp.VulkanRenderer(canvas)
else:
    canvas = tp.Canvas("threepp - threepp.ui", antialiasing=4)
    renderer = tp.GLRenderer(canvas)
    renderer.shadow_map_enabled = True
ui = tp.ui.Document(canvas)  # create AFTER the renderer

scene = tp.Scene()
scene.background = 0x202830

camera = tp.PerspectiveCamera(60, canvas.aspect(), 0.1, 100)
camera.position.set(0, 2, 6)
controls = tp.OrbitControls(camera, canvas)
controls.enable_damping = True

scene.add(tp.HemisphereLight(0xffffff, 0x333344, 1.0))
key = tp.DirectionalLight(0xffffff, 3.0 if VULKAN else 2.5)
key.position.set(5, 10, 7)
key.cast_shadow = not VULKAN
scene.add(key)

mat = tp.MeshStandardMaterial()
mat.color = 0xff8800
mat.roughness = 0.4
mat.metalness = 0.1
knot = tp.Mesh(tp.TorusKnotGeometry(0.7, 0.25, 128, 64), mat)
knot.cast_shadow = not VULKAN
scene.add(knot)

ground = tp.Mesh(tp.PlaneGeometry(40, 40), tp.MeshStandardMaterial())
ground.position.y = -1.6
ground.rotate_x(-math.pi / 2)
ground.receive_shadow = not VULKAN
scene.add(ground)

canvas.on_window_resize(resize_handler(camera, renderer))

state = {"spin": True, "speed": 0.6, "fps": 0.0}
clock = tp.Clock()


def material_changed(_):
    if VULKAN:
        mat.needs_update()   # the deferred renderer keeps materials in a GPU buffer


def reset_view():
    camera.position.set(0, 2, 6)
    controls.target = tp.Vector3(0, 0, 0)


panel = ui.add(tp.ui.Panel("Material & Scene (Vulkan)" if VULKAN else "Material & Scene"))
panel.set_style("left: 10px; top: 10px; width: 290px")
panel.slider("roughness", mat, "roughness", 0.0, 1.0, on_change=material_changed)
panel.slider("metalness", mat, "metalness", 0.0, 1.0, on_change=material_changed)
panel.color("color", mat, "color", on_change=material_changed)
if not VULKAN:
    panel.checkbox("wireframe", mat, "wireframe")
panel.separator()
panel.checkbox("spin", state, "spin")
panel.slider("speed", state, "speed", 0.0, 3.0)
panel.button("reset view", reset_view)
panel.separator()
panel.body.add(tp.ui.Label(lambda: f"{state['fps']:.0f} fps"))


def animate():
    dt = clock.get_delta()
    if dt > 0:
        state["fps"] += (1.0 / dt - state["fps"]) * 0.05
    if state["spin"]:
        knot.rotation.y += dt * state["speed"]
    controls.update()
    renderer.render(scene, camera)
    ui.render(renderer)                             # draw the UI on top


canvas.animate(animate)
