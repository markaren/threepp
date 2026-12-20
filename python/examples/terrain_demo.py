"""
Procedural terrain generator — Python demo.

Generates a heightfield via multifractal noise (fBm / Ridged / Hybrid)
with optional hydraulic + thermal erosion, and bakes a slope/altitude
splat texture (grass / scree / rock / snow). A threepp.ui panel exposes
four species presets and the key generation knobs.

    python terrain_demo.py
    python terrain_demo.py --shot out.png
"""

import argparse
import threading
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))

import threepp as tp

PRESET_NAMES = ["Alpine", "Rolling Hills", "Desert Mesa", "Volcanic"]
NOISE_TYPES   = sorted(tp.NoiseType.__members__.values(), key=int)
EROSION_TYPES = sorted(tp.ErosionType.__members__.values(), key=int)
NOISE_NAMES   = [t.name for t in NOISE_TYPES]
EROSION_NAMES = ["None" if t.name == "Off" else t.name for t in EROSION_TYPES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", metavar="PNG")
    args = ap.parse_args()
    headless = bool(args.shot)

    canvas = tp.Canvas("threepp - Procedural Terrain", width=1200, height=750,
                       antialiasing=4, headless=headless)
    renderer = tp.GLRenderer(canvas)
    renderer.shadow_map_enabled = True
    renderer.tone_mapping = tp.ToneMapping.ACESFilmic
    renderer.tone_mapping_exposure = 1.1

    scene = tp.Scene()
    scene.background = 0x8ab4d4

    scene.add(tp.HemisphereLight(0xd0e8ff, 0x304020, 0.7))
    sun = tp.DirectionalLight(0xfff8e0, 3.0)
    sun.position.set(600, 800, 400)
    sun.cast_shadow = True
    sun.set_shadow_frustum(-900, 900, 900, -900)
    sun.set_shadow_bias(-0.0005)
    scene.add(sun)

    w, h = canvas.size()
    camera = tp.PerspectiveCamera(55, w / h, 1, 8000)
    camera.position.set(0, 600, 1400)
    camera.look_at(tp.Vector3(0, 0, 0))

    controls = tp.OrbitControls(camera, canvas)
    controls.target = tp.Vector3(0, 50, 0)
    controls.min_distance = 50
    controls.max_distance = 5000

    ui = tp.ui.Document(canvas) if not headless else None

    # ── terrain state ────────────────────────────────────────────────────────
    gen = tp.TerrainGenerator(1337)
    params = tp.TerrainParams()
    tp.apply_terrain_preset(0, params)      # start as Alpine
    params.resolution = 512                  # higher res → smoother splat
    params.ao_strength = 1.0                # GL has no IBL fill: darken the hollows a little

    pending   = [None]   # result from worker: (geometry, texture) or None
    built     = [24000.0]  # world size of what was built last
    rebuilding = [False]
    status     = [""]

    # Current terrain mesh (None until first build)
    terrain_mesh = [None]

    def _rebuild_worker(p):
        nonlocal pending
        g = tp.TerrainGenerator(p.seed)
        g.build_field(p)
        if p.erosion != tp.ErosionType.Off:
            g.erode(p)
        geo = g.make_geometry(p)
        tex = g.bake_splat_texture(p)
        built[0] = p.world_size
        pending[0] = (geo, tex)
        rebuilding[0] = False
        status[0] = ""

    def trigger_rebuild():
        if rebuilding[0]:
            return
        rebuilding[0] = True
        status[0] = "Building..."
        p = _copy_params(params)
        threading.Thread(target=_rebuild_worker, args=(p,), daemon=True).start()

    def _copy_params(src):
        dst = tp.TerrainParams()
        tp.terrain_from_json(tp.terrain_to_json(src), dst)
        return dst

    def apply_pending():
        if pending[0] is None:
            return
        geo, tex = pending[0]
        pending[0] = None

        mat = tp.MeshStandardMaterial()
        mat.roughness = 0.92
        mat.metalness = 0.0
        mat.map = tex

        mesh = tp.Mesh(geo, mat)
        mesh.cast_shadow    = True
        mesh.receive_shadow = True

        # frame the landscape just built: the presets run from 6 to 24 km across
        size = built[0]
        camera.position.set(0, size * 0.28, size * 0.62)
        controls.target = tp.Vector3(0, 0, 0)
        controls.max_distance = size * 3
        camera.far = size * 6
        camera.near = size * 0.001
        camera.update_projection_matrix()
        sun.position.set(size * 0.5, size * 0.67, size * 0.33)
        sun.set_shadow_frustum(-size * 0.75, size * 0.75, size * 0.75, -size * 0.75)

        if terrain_mesh[0] is not None:
            scene.remove(terrain_mesh[0])
        scene.add(mesh)
        terrain_mesh[0] = mesh

        def on_resize(w, h):
            camera.aspect = w / max(h, 1); camera.update_projection_matrix(); renderer.set_size(w, h)
        canvas.on_window_resize(on_resize)

    # ── Panel ────────────────────────────────────────────────────────────────
    class Choices:
        """The two enums of params as the index of their name, for the selects."""

        @property
        def noise(self):
            return int(params.noise_type)

        @noise.setter
        def noise(self, i):
            params.noise_type = NOISE_TYPES[i]

        @property
        def erosion(self):
            return int(params.erosion)

        @erosion.setter
        def erosion(self, i):
            params.erosion = EROSION_TYPES[i]

    def choose_preset(i):
        tp.apply_terrain_preset(i, params)
        params.resolution  = 512
        params.ao_strength = 1.0
        trigger_rebuild()

    def generate():
        if not rebuilding[0]:
            trigger_rebuild()

    if ui:
        choices = Choices()
        panel = ui.add(tp.ui.Panel("Terrain"))
        panel.set_style("left: 10px; top: 10px; width: 310px")

        preset = panel.section("Preset")
        buttons = preset.body.add(tp.ui.Element())
        buttons.set_style("display: flex; flex-wrap: wrap; gap: 6px")
        for i, name in enumerate(PRESET_NAMES):
            buttons.add(tp.ui.Button(name, lambda i=i: choose_preset(i)))

        noise = panel.section("Noise")
        noise.select("Type", choices, "noise", NOISE_NAMES)
        noise.slider("Amplitude (m)", params, "amplitude", 50, 800)
        noise.slider("Feature scale", params, "feature_scale", 100, 1000)
        noise.slider("Octaves", params, "octaves", 1, 10, 1)
        noise.slider("Warp", params, "warp", 0, 1)
        noise.slider("Ridge sharp.", params, "ridge_sharpness", 0, 1)
        noise.slider("Height exp.", params, "height_exponent", 0.5, 2.5)
        noise.slider("Terraces", params, "terraces", 0, 20, 1)

        erosion = panel.section("Erosion")
        erosion.select("Mode", choices, "erosion", EROSION_NAMES)
        erosion.slider("River strength", params, "river_strength", 0.0, 3.0)
        erosion.slider("Age", params, "erosion_age", 0, 400, 1)
        erosion.slider("Talus angle", params, "talus_angle", 15, 55)
        erosion.slider("Cliffs", params, "cliff_amount", 0, 1)

        texturing = panel.section("Texturing")
        texturing.slider("Snow line", params, "snow_line", 0, 2.0)
        texturing.slider("Forest line", params, "forest_line", 0, 1.2)
        texturing.slider("Turf slope", params, "turf_slope", 10, 60)

        generate_button = panel.button("Generate", generate)
        status_label = panel.body.add(tp.ui.Label(lambda: status[0]))

    # ── render loop ──────────────────────────────────────────────────────────
    trigger_rebuild()   # first build

    def frame():
        apply_pending()
        controls.update()
        renderer.render(scene, camera)
        if ui:
            generate_button.text = "Generating..." if rebuilding[0] else "Generate"
            status_label.visible = bool(status[0])
            ui.render(renderer)

        if args.shot and terrain_mesh[0] is not None and not rebuilding[0]:
            renderer.save_frame(args.shot)
            canvas.close()

    canvas.animate(frame)


if __name__ == "__main__":
    main()
