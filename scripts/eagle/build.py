"""Build the white-tailed eagle as glTF. Needs NumPy, SciPy and Pillow; no renderer, no GPU.

    python scripts/eagle/build.py [--out FOLDER]

eagle.glb          one rig that perches, takes off, flies and lands
eagle_perched.glb  the perched bird alone, with no skeleton or shape targets
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eagle  # noqa: E402
import flight as FL  # noqa: E402
import landing as LA  # noqa: E402
import rig  # noqa: E402
import takeoff as TO  # noqa: E402
from glb import GLB  # noqa: E402


def add_material(glb, name, spec, cache):
    def tex(img, repeat=False):
        key = (id(img), repeat)
        if key not in cache:
            cache[key] = glb.texture(img, repeat=repeat)
        return cache[key]

    repeat = spec.get("repeat", False)
    kw = dict(roughness=spec.get("roughness", 0.6), double=spec.get("double", False))
    if "map" in spec:
        kw["albedo"] = tex(spec["map"], repeat)
    if "normal" in spec:
        kw["normal"] = tex(spec["normal"], repeat)
        kw["normal_scale"] = spec.get("normal_scale", 1.0)
    if spec.get("rough_map") is not None:
        kw["rough_map"] = tex(spec["rough_map"], repeat)
    if "specular" in spec:
        kw["specular"] = spec["specular"]
    if "clearcoat" in spec:
        kw["clearcoat"] = spec["clearcoat"]
    if "alpha_test" in spec:
        kw["alpha_cutoff"] = spec["alpha_test"]
    return glb.material(name, **kw)


def write_perched(path):
    pieces, _ = eagle.build(verbose=False)
    glb, cache = GLB(), {}
    root = glb.node("WhiteTailedEagle")
    for name, builder, spec in pieces:
        P, N, UV, C, I = builder.arrays()
        mat = add_material(glb, name, spec, cache)
        prim = glb.primitive(P, N, I, mat, uv=UV, color=C if spec.get("vertex", True) else None)
        glb.node(name, mesh=glb.mesh(name, [prim]), parent=root)
    glb.save(path)


def top_four(W):
    idx = np.argsort(-W, axis=1, kind="stable")[:, :4]
    w = np.take_along_axis(W, idx, 1)
    w = w / w.sum(1, keepdims=True)
    idx = np.where(w > 0, idx, 0)
    return idx.astype(np.uint8), w.astype(np.float32)


def clips(takeoff):
    """name -> (times, [(rotations, translations, shape weights per region)])."""
    flying = dict(wing=0.0, hand=0.0, body=0.0, tail=0.0, legs=0.0)

    def fly(pose):
        R, T = FL.local_pose(pose)
        return R, T, flying

    def glide(t):
        p = dict(FL.GLIDE)
        w = np.sin(2 * np.pi * t / 3.0)
        p["shoulder"] = (p["shoulder"][0] + 0.8 * w, p["shoulder"][1], p["shoulder"][2] + 1.6 * w)
        p["fingers"] = (0.0, 0.0, p["fingers"][2] + 2.5 * np.sin(4 * np.pi * t / 3.0))
        p["lift"] = 0.006 * w
        return p

    landing = LA.Landing(takeoff)
    land_t = np.linspace(0, LA.LENGTH, int(LA.LENGTH * 30) + 1)
    idle_t = np.linspace(0, 4.0, 61)
    up_t = np.linspace(0, TO.LENGTH, int(TO.LENGTH * 30) + 1)
    flap_t = np.linspace(0, FL.PERIOD, 32)
    glide_t = np.linspace(0, 3.0, 46)
    seq_t = np.linspace(0, 6 * FL.PERIOD, 150)
    return {"Perched": (idle_t, [takeoff.pose(0.0, look=np.sin(2 * np.pi * t / 4.0)) for t in idle_t]),
            "TakeOff": (up_t, [takeoff.pose(t) for t in up_t]),
            "Land": (land_t, [landing.pose(t) for t in land_t]),
            "Flap": (flap_t, [fly(FL.beat(t / FL.PERIOD)) for t in flap_t]),
            "Glide": (glide_t, [fly(glide(t)) for t in glide_t]),
            "FlapGlide": (seq_t, [fly(FL.sequence(t, seq_t[-1])) for t in seq_t])}


def quats(matrices):
    q = Rotation.from_matrix(np.stack(matrices)).as_quat()
    for k in range(1, len(q)):  # keep neighbouring keys on the same side
        if np.dot(q[k], q[k - 1]) < 0:
            q[k] = -q[k]
    return q


def write_rig(path):
    parts, Rf, Tf = rig.build(verbose=False)
    takeoff = TO.Takeoff(Rf, Tf)
    glb, cache = GLB(), {}
    nodes = []
    for j, name in enumerate(FL.JOINTS):
        p = FL.PARENT[j]
        offset = FL.BIND[j] - (FL.BIND[p] if p >= 0 else 0)
        nodes.append(glb.node(name, translation=offset, parent=nodes[p] if p >= 0 else None))
    skin = glb.skin(nodes, FL.BIND, skeleton=nodes[0])
    shaped = []  # (node, region)
    for part in parts:
        mat = add_material(glb, part.name, part.material, cache)
        joints, weights = top_four(part.W)
        prim = glb.primitive(part.P, part.N, part.I, mat, uv=part.UV,
                             color=part.C if part.material.get("vertex", True) else None,
                             joints=joints, weights=weights, morphs=[(part.dP, part.dN)])
        mesh = glb.mesh(part.name, [prim], target_names=["Perched"])
        shaped.append((glb.node(part.name, mesh=mesh, skin=skin), part.region))
        glb.doc["meshes"][mesh]["weights"] = [1.0]

    # the file opens as the bird on its rock
    R, T, _ = takeoff.pose(0.0, look=0.0)
    for j in range(FL.NJ):
        p = FL.PARENT[j]
        node = glb.doc["nodes"][nodes[j]]
        node["rotation"] = [float(v) for v in Rotation.from_matrix(R[j]).as_quat()]
        node["translation"] = [float(v) for v in FL.BIND[j] - (FL.BIND[p] if p >= 0 else 0) + T[j]]

    for name, (times, poses) in clips(takeoff).items():
        channels = []
        for j in range(FL.NJ):
            p = FL.PARENT[j]
            offset = FL.BIND[j] - (FL.BIND[p] if p >= 0 else 0)
            channels.append((nodes[j], "rotation", quats([R[j] for R, _, _ in poses])))
            channels.append((nodes[j], "translation", np.stack([offset + T[j] for _, T, _ in poses])))
        for node, region in shaped:
            channels.append((node, "weights", np.array([[mu[region]] for _, _, mu in poses])))
        glb.animation(name, times, channels)
    glb.save(path)


def build(folder):
    """Write both files into `folder` and return their paths (the rig first)."""
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, write in (("eagle.glb", write_rig), ("eagle_perched.glb", write_perched)):
        path = os.path.join(folder, name)
        write(path)
        print(f"{path}  {os.path.getsize(path) / 1e6:.1f} MB", flush=True)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(HERE, "out"), help="folder for the .glb files")
    build(ap.parse_args().out)


if __name__ == "__main__":
    main()
