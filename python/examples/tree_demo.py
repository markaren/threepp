"""Procedural tree generator — Python demo.

Grows a trunk and its foliage (TreeGenerator) with bark and leaf textures drawn
in code (no external files). A threepp.ui panel exposes the main TreeParams knobs and
seven species presets, the last two of them bushes. For a tree with levels of detail, see tp.make_tree.

    python tree_demo.py
    python tree_demo.py --shot out.png
"""
import argparse
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import threepp as tp

PRESETS = ["Oak", "Spruce", "Birch", "Willow", "Pine", "Hazel", "Grey willow", "Custom"]


def make_tree(params, bark_seed=None):
    """Build trunk + leaf geometry + materials from params, and count the skeleton's nodes.
    Thread-safe (GIL released in C++)."""
    gen = tp.TreeGenerator(params.seed)
    gen.build_skeleton(params)
    trunk_geo = gen.make_trunk_geometry(params)
    leaf_geo  = gen.make_leaf_geometry(params)

    bseed = bark_seed if bark_seed is not None else params.seed
    bark_alb, bark_nrm = tp.make_bark_textures(256, bseed,
                                                base_color=params.bark_color, style=params.bark_style)
    bark_alb.repeat.set(3, 0.5)     # one tile is then 0.5 x 1 m of bark
    bark_nrm.repeat.set(3, 0.5)

    trunk_mat = tp.MeshStandardMaterial()
    trunk_mat.map          = bark_alb
    trunk_mat.normal_map   = bark_nrm
    trunk_mat.normal_scale = tp.Vector2(0.8, 0.8)
    trunk_mat.roughness    = 0.9
    trunk_mat.metalness    = 0.0
    trunk_mat.vertex_colors = True  # twigs darker than the trunk

    leaf_mat = tp.MeshStandardMaterial()
    leaf_mat.map        = tp.make_foliage_texture(params)
    leaf_mat.alpha_test = tp.foliage_alpha_test(params)
    leaf_mat.side       = tp.Side.Double
    leaf_mat.roughness  = 0.75
    leaf_mat.vertex_colors = True   # the crown's own shade, baked per leaf

    return trunk_geo, trunk_mat, leaf_geo, leaf_mat, gen.node_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", metavar="PNG")
    args = ap.parse_args()
    headless = bool(args.shot)

    canvas = tp.Canvas("threepp - Procedural Tree", width=1100, height=750,
                       antialiasing=4, headless=headless)
    renderer = tp.GLRenderer(canvas)
    renderer.shadow_map_enabled = True
    renderer.tone_mapping = tp.ToneMapping.ACESFilmic
    renderer.tone_mapping_exposure = 1.15

    scene = tp.Scene()
    scene.background = 0x8ab4d4

    scene.add(tp.HemisphereLight(0xcfe8ff, 0x5a6040, 2.6))
    sun = tp.DirectionalLight(0xfff5e0, 3.5)
    sun.position.set(8, 14, 6)
    sun.cast_shadow = True
    sun.set_shadow_frustum(-18, 18, 18, -18)
    sun.set_shadow_bias(-0.001)
    scene.add(sun)

    ground = tp.Mesh(tp.PlaneGeometry(40, 40), tp.MeshStandardMaterial())
    ground.material.color    = 0x3a4a2a
    ground.material.roughness = 0.95
    ground.rotation.x = -math.pi / 2
    ground.receive_shadow = True
    scene.add(ground)

    # ---- current tree meshes (swapped each rebuild) ----
    current_meshes = [None, None]  # [trunk, leaf]

    params = tp.TreeParams()
    tp.apply_tree_preset(0, params)   # start as Oak

    state = {
        "preset":      0,
        "dirty":       True,   # rebuild on first frame
        "rebuilding":  False,
        # mirror a few TreeParams for the panel's sliders
        "trunk_height": params.trunk_height,
        "trunk_radius": params.trunk_radius,
        "crown_shape":  int(params.crown_shape),
        "crown_rx":     params.crown_radius_x,
        "crown_rz":     params.crown_radius_z,
        "crown_h":      params.crown_height,
        "attractors":   params.attractor_count,
        "seg_len":      params.segment_length,
        "randomness":   params.randomness,
        "tropism":      params.tropism,
        "leaf_style":   int(params.leaf_style),
        "leaf_size":    params.leaf_size,
        "leaf_density": params.leaf_density,
        "leaf_clump":   params.leaf_clumping,
        "seed":         params.seed,
        "node_count":   0,
        "fps":          0.0,
    }

    pending = [None]   # what make_tree returns, when ready

    def _rebuild_worker(p):
        pending[0] = make_tree(p)
        state["rebuilding"] = False

    def trigger_rebuild():
        if state["rebuilding"]:
            return
        state["rebuilding"] = True
        p = tp.TreeParams()
        tp.apply_tree_preset(state["preset"], p)    # what the panel has no slider for
        p.seed             = state["seed"]
        p.trunk_height     = state["trunk_height"]
        p.trunk_radius     = state["trunk_radius"]
        p.crown_shape      = tp.CrownShape(state["crown_shape"])
        p.crown_radius_x   = state["crown_rx"]
        p.crown_radius_z   = state["crown_rz"]
        p.crown_height     = state["crown_h"]
        p.attractor_count  = state["attractors"]
        p.segment_length   = state["seg_len"]
        p.randomness       = state["randomness"]
        p.tropism          = state["tropism"]
        p.leaf_style       = tp.LeafStyle(state["leaf_style"])
        p.leaf_size        = state["leaf_size"]
        p.leaf_density     = state["leaf_density"]
        p.leaf_clumping    = state["leaf_clump"]
        threading.Thread(target=_rebuild_worker, args=(p,), daemon=True).start()

    def apply_pending():
        if pending[0] is None:
            return
        trunk_geo, trunk_mat, leaf_geo, leaf_mat, state["node_count"] = pending[0]
        pending[0] = None
        # Remove old meshes by reference (avoids iterating children as T&)
        if current_meshes[0] is not None:
            scene.remove(current_meshes[0])
        if current_meshes[1] is not None:
            scene.remove(current_meshes[1])
        trunk = tp.Mesh(trunk_geo, trunk_mat)
        trunk.cast_shadow = True
        leaf  = tp.Mesh(leaf_geo, leaf_mat)
        leaf.cast_shadow = True
        scene.add(trunk)
        scene.add(leaf)
        current_meshes[0] = trunk
        current_meshes[1] = leaf

    camera = tp.PerspectiveCamera(50, canvas.aspect(), 0.1, 200)
    camera.position.set(0, 6, 14)

    if headless:
        trigger_rebuild()
        import time
        while state["rebuilding"]:
            time.sleep(0.01)
        apply_pending()
        camera.look_at(0, 5, 0)
        renderer.render(scene, camera)
        renderer.save_frame(args.shot)
        print(f"saved {args.shot}")
        return

    controls = tp.OrbitControls(camera, canvas)
    controls.target = tp.Vector3(0, 4, 0)
    controls.enable_damping = True

    def on_resize(w, h):
        camera.aspect = w / max(h, 1)
        camera.update_projection_matrix()
        renderer.set_size(w, h)
    canvas.on_window_resize(on_resize)

    CROWN_NAMES  = ["Sphere", "Ellipsoid", "Cone", "Hemisphere", "Cylinder", "Ovoid"]
    LEAF_NAMES   = ["Quad", "Cluster", "CrossQuad", "Blob", "Frond", "Blade", "Leaf", "Needle"]

    def choose_preset(i):
        state["preset"] = i
        p = tp.TreeParams()
        p.seed = state["seed"]
        tp.apply_tree_preset(i, p)
        state["trunk_height"] = p.trunk_height
        state["trunk_radius"] = p.trunk_radius
        state["crown_shape"]  = int(p.crown_shape)
        state["crown_rx"]     = p.crown_radius_x
        state["crown_rz"]     = p.crown_radius_z
        state["crown_h"]      = p.crown_height
        state["attractors"]   = p.attractor_count
        state["seg_len"]      = p.segment_length
        state["randomness"]   = p.randomness
        state["tropism"]      = p.tropism
        state["leaf_style"]   = int(p.leaf_style)
        state["leaf_size"]    = p.leaf_size
        state["leaf_density"] = p.leaf_density
        state["leaf_clump"]   = p.leaf_clumping
        state["dirty"]        = True

    def changed(_):
        state["dirty"] = True

    def rebuild():
        if not state["rebuilding"]:
            state["dirty"] = False
            trigger_rebuild()

    ui = tp.ui.Document(canvas)
    panel = ui.add(tp.ui.Panel("Tree Generator"))
    panel.set_style("left: 12px; top: 12px; width: 300px")

    # ── Presets ────────────────────────────────────────────────────────
    presets = panel.section("Species preset")
    buttons = presets.body.add(tp.ui.Element())
    buttons.set_style("display: flex; flex-wrap: wrap; gap: 6px")
    for i, name in enumerate(PRESETS[:-1]):
        buttons.add(tp.ui.Button(name, lambda i=i: choose_preset(i)))

    panel.separator()
    panel.slider("seed", state, "seed", 1, 9999, 1, on_change=changed)

    trunk = panel.section("Trunk")
    trunk.slider("height", state, "trunk_height", 0.1, 12.0, on_change=changed)
    trunk.slider("radius", state, "trunk_radius", 0.01, 0.5, on_change=changed)

    crown = panel.section("Crown")
    crown.select("shape", state, "crown_shape", CROWN_NAMES, on_change=changed)
    crown.slider("radius X", state, "crown_rx", 0.5, 8.0, on_change=changed)
    crown.slider("radius Z", state, "crown_rz", 0.5, 8.0, on_change=changed)
    crown.slider("height", state, "crown_h", 1.0, 12.0, on_change=changed)

    growth = panel.section("Growth")
    growth.slider("attractors", state, "attractors", 100, 10000, 1, on_change=changed)
    growth.slider("seg length", state, "seg_len", 0.1, 0.8, on_change=changed)
    growth.slider("randomness", state, "randomness", 0.0, 0.3, on_change=changed)
    growth.slider("tropism", state, "tropism", -0.2, 0.2, on_change=changed)

    leaves = panel.section("Leaves")
    leaves.select("style", state, "leaf_style", LEAF_NAMES, on_change=changed)
    leaves.slider("size", state, "leaf_size", 0.02, 1.5, on_change=changed)
    leaves.slider("density", state, "leaf_density", 0.1, 1.0, on_change=changed)
    leaves.slider("clumping", state, "leaf_clump", 0.0, 0.9, on_change=changed)

    panel.separator()
    line = panel.body.add(tp.ui.Element())
    line.set_style("display: flex; gap: 8px; align-items: center")
    rebuild_button = line.add(tp.ui.Button("Rebuild", rebuild))
    changed_label = line.add(tp.ui.Label("(params changed)"))
    panel.body.add(tp.ui.Label(lambda: f"{state['node_count']} nodes, {state['fps']:.0f} fps"))

    clock = tp.Clock()

    def frame():
        dt = clock.get_delta()
        if dt > 0:
            state["fps"] += (1.0 / dt - state["fps"]) * 0.05
        apply_pending()
        if state["dirty"] and not state["rebuilding"]:
            state["dirty"] = False
            trigger_rebuild()
        busy = state["rebuilding"]
        rebuild_button.text = "Building..." if busy else "Rebuild"
        changed_label.visible = state["dirty"] and not busy
        controls.update()
        renderer.render(scene, camera)
        ui.render(renderer)

    print(__doc__)
    canvas.animate(frame)


if __name__ == "__main__":
    main()
