"""Meshes every part of body.py and writes them to one .npz (positions, normals, triangles, bones, weights).

    python build_body.py out.npz [--draft] [--only name,name]
"""
import argparse
import time

import numpy as np
import torch

import body
import rig as R
import sdf
from sdf import T

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--draft", action="store_true", help="twice the grid spacing")
ap.add_argument("--only", default="")
a = ap.parse_args()

rig = R.Rig()

# ---------------------------------------------------------------- smooth weights of the under-body
# Each bone owns a line segment; a vertex follows the bones whose segments are nearest, blended over
# a few centimetres at the joints. Only bones that meet at a joint may share a vertex.
J = {k: h for k, (_, h) in R.joints().items()}


def suit_weights(pos):
    """Weights by position along the limb. pos on both sides; returns (N, 4) bones and weights."""
    n = len(pos)
    W = {}

    def add(name, w):
        W[name] = W.get(name, 0) + w

    side = np.where(pos[:, 0] >= 0, 1.0, -1.0)
    p = pos * np.stack([side, np.ones(n), np.ones(n)], 1)

    def ramp(x, c, half):
        t = np.clip((x - c) / (2 * half) + 0.5, 0, 1)
        return t * t * (3 - 2 * t)

    y = p[:, 1]
    # how much of the vertex belongs to the arm and to the leg
    va = (p - R.SHOULDER) @ R.ARM_DIR
    ua = (p - R.SHOULDER) @ R.ARM_OUT
    arm = ramp(va + 0.35 * ua, 0.000, 0.034) * ramp(ua, -0.078, 0.016) * (p[:, 0] > 0.10)
    below = (p - R.HIP) @ np.array([0.35, -1.0, 0.0])
    leg = ramp(below, 0.015, 0.050) * ramp(p[:, 0], 0.012, 0.020)
    leg = np.where(y < 0.80, 1.0, leg)
    trunk = (1 - arm) * (1 - leg)

    # spine
    s1, s2, s3 = ramp(y, 1.060, 0.040), ramp(y, 1.140, 0.045), ramp(y, 1.225, 0.045)
    nk = ramp(y + 0.15 * p[:, 2], 1.496, 0.024)
    hd = ramp(y, J["head"][1], 0.020)
    add("pelvis", trunk * (1 - s1))
    add("spine_01", trunk * s1 * (1 - s2))
    add("spine_02", trunk * s1 * s2 * (1 - s3))
    add("spine_03", trunk * s1 * s2 * s3 * (1 - nk))
    add("neck_01", trunk * nk * (1 - hd))
    add("head", trunk * nk * hd)
    # arm
    ve = (p - R.ELBOW) @ R.ARM_DIR
    vw = (p - R.WRIST) @ R.ARM_DIR
    el, wr = ramp(ve, 0.0, 0.026), ramp(vw, 0.0, 0.014)
    add("upperarm", arm * (1 - el))
    add("lowerarm", arm * el * (1 - wr))
    add("hand", arm * el * wr)
    # leg
    kn = ramp(R.KNEE[1] - y, 0.0, 0.032)
    an = ramp(R.ANKLE[1] - y, 0.0, 0.016)
    add("thigh", (1 - arm) * leg * (1 - kn))
    add("calf", (1 - arm) * leg * kn * (1 - an))
    add("foot", (1 - arm) * leg * kn * an)

    names = list(W)
    M = np.stack([W[k] for k in names], 1)
    order = np.argsort(-M, axis=1)[:, :4]
    w = np.take_along_axis(M, order, 1)
    w = w / w.sum(1, keepdims=True)
    centre = ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head")
    il = np.array([rig.idx[k if k in centre else k + "_l"] for k in names])
    ir = np.array([rig.idx[k if k in centre else k + "_r"] for k in names])
    b = np.where((side > 0)[:, None], il[order], ir[order])
    b[w <= 0] = 0
    return b, w


out = {}
total = 0
t0 = time.time()
only = set(filter(None, a.only.split(",")))
for part in body.parts():
    if only and part["name"] not in only:
        continue
    t = time.time()
    kw = {k: part[k] for k in ("h", "error", "keep", "normal_dev") if k in part}
    kw.setdefault("error", 0.0003)
    if a.draft:
        kw["h"] = kw.get("h", 0.002) * 2
    with torch.no_grad():
        try:
            pos, nrm, tri = sdf.mesh(part["f"], part["lo"], part["hi"], **kw)
        except ValueError as e:
            raise SystemExit(f"{part['name']}: {e}")
    sides = [("", pos, nrm, tri)]
    if part["mirror"]:
        m = np.array([-1, 1, 1], np.float32)
        sides = [("_l", pos, nrm, tri), ("_r", pos * m, nrm * m, tri[:, ::-1])]
    for s, p, n, f in sides:
        if part["bone"] is None:
            b, w = suit_weights(p)
        else:
            bone = part["bone"]
            if s == "_r" and bone.endswith("_l"):
                bone = bone[:-2] + "_r"
            b = np.zeros((len(p), 4), int)
            b[:, 0] = rig.idx[bone]
            w = np.zeros((len(p), 4))
            w[:, 0] = 1
        key = part["name"] + s
        for k, v in dict(pos=p, nrm=n, tri=f, bone=b, weight=w, mat=np.array(part["mat"])).items():
            out[f"{key}/{k}"] = v
        total += len(f)
    print(f"{part['name']:18s} {len(tri):6d} tris {len(pos):6d} verts  {time.time() - t:5.1f} s", flush=True)
np.savez(a.out, **out)
print(f"{total} triangles, {time.time() - t0:.0f} s")
