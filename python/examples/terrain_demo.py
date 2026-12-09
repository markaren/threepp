"""
Procedural terrain generator — Python demo.

Generates a heightfield via multifractal noise (fBm / Ridged / Hybrid)
with optional hydraulic + thermal erosion, and bakes a slope/altitude
splat texture (grass / scree / rock / snow). An ImGui panel exposes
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
NOISE_NAMES  = ["fBm", "Ridged", "Hybrid"]
EROSION_NAMES = ["None", "Hydraulic", "Thermal", "Both"]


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

    ui = tp.ImguiContext(canvas, renderer) if (tp.HAS_IMGUI and not headless) else None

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

    # ── ImGui ────────────────────────────────────────────────────────────────
    imgui = tp.imgui  # widget functions must be called inside ui.render(callback)

    def draw_ui():
        nonlocal params

        imgui.set_next_window_size(310, 620)
        imgui.set_next_window_pos(10, 10)
        imgui.begin("Terrain")

        # Preset buttons
        imgui.text("Preset")
        imgui.separator()
        for i, name in enumerate(PRESET_NAMES):
            if imgui.button(name):
                tp.apply_terrain_preset(i, params)
                params.resolution  = 512
                params.ao_strength = 1.0
                trigger_rebuild()
            if i < len(PRESET_NAMES) - 1:
                imgui.same_line()
        imgui.spacing()

        # Noise
        imgui.text("Noise")
        imgui.separator()
        noise_idx = int(params.noise_type)
        ch, noise_idx = imgui.combo("Type", noise_idx, NOISE_NAMES)
        if ch:
            params.noise_type = [tp.NoiseType.fBm, tp.NoiseType.Ridged, tp.NoiseType.Hybrid][noise_idx]
        ch, v = imgui.slider_float("Amplitude (m)", params.amplitude, 50, 800)
        if ch: params.amplitude = v
        ch, v = imgui.slider_float("Feature scale", params.feature_scale, 100, 1000)
        if ch: params.feature_scale = v
        ch, v = imgui.slider_int("Octaves", params.octaves, 1, 10)
        if ch: params.octaves = v
        ch, v = imgui.slider_float("Warp", params.warp, 0, 1)
        if ch: params.warp = v
        ch, v = imgui.slider_float("Ridge sharp.", params.ridge_sharpness, 0, 1)
        if ch: params.ridge_sharpness = v
        ch, v = imgui.slider_float("Height exp.", params.height_exponent, 0.5, 2.5)
        if ch: params.height_exponent = v
        ch, v = imgui.slider_int("Terraces", params.terraces, 0, 20)
        if ch: params.terraces = v
        imgui.spacing()

        # Erosion
        imgui.text("Erosion")
        imgui.separator()
        er_idx = int(params.erosion)
        ch, er_idx = imgui.combo("Mode", er_idx, EROSION_NAMES)
        if ch:
            params.erosion = [tp.ErosionType.Off, tp.ErosionType.Hydraulic,
                              tp.ErosionType.Thermal, tp.ErosionType.Both][er_idx]
        ch, v = imgui.slider_float("River strength", params.river_strength, 0.0, 3.0)
        if ch: params.river_strength = v
        ch, v = imgui.slider_int("Age", params.erosion_age, 0, 400)
        if ch: params.erosion_age = v
        ch, v = imgui.slider_float("Talus angle", params.talus_angle, 15, 55)
        if ch: params.talus_angle = v
        ch, v = imgui.slider_float("Cliffs", params.cliff_amount, 0, 1)
        if ch: params.cliff_amount = v
        imgui.spacing()

        # Texturing
        imgui.text("Texturing")
        imgui.separator()
        ch, v = imgui.slider_float("Snow line", params.snow_line, 0, 2.0)
        if ch: params.snow_line = v
        ch, v = imgui.slider_float("Forest line", params.forest_line, 0, 1.2)
        if ch: params.forest_line = v
        ch, v = imgui.slider_float("Turf slope", params.turf_slope, 10, 60)
        if ch: params.turf_slope = v
        imgui.spacing()

        # Generate button
        lbl = "Generating..." if rebuilding[0] else "Generate"
        if imgui.button(lbl) and not rebuilding[0]:
            trigger_rebuild()
        if status[0]:
            imgui.text(status[0])

        imgui.end()

    # ── render loop ──────────────────────────────────────────────────────────
    trigger_rebuild()   # first build

    def frame():
        apply_pending()
        controls.update()
        renderer.render(scene, camera)
        if ui:
            controls.enabled = not ui.want_capture_mouse
            ui.render(draw_ui)

        if args.shot and terrain_mesh[0] is not None and not rebuilding[0]:
            renderer.save_frame(args.shot)
            canvas.close()

    canvas.animate(frame)


if __name__ == "__main__":
    main()
