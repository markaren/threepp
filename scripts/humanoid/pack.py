"""Writes the body and its rig as one .glb, compressed with EXT_meshopt_compression.

    python pack.py body.npz humanoid.glb

One skinned mesh with one primitive per material. Positions keep 0.06 mm, normals 10 bits.
"""
import ctypes
import json
import struct
import sys

import numpy as np

import rig as R
from sdf import meshopt

MATERIALS = {
    # name: (base colour (linear), metalness, roughness, emissive, strength)
    "shell": ((0.040, 0.042, 0.047), 0.0, 0.38, None, 1),
    "frame": ((0.012, 0.012, 0.014), 0.55, 0.36, None, 1),
    "suit": ((0.0125, 0.0135, 0.0165), 0.0, 0.68, None, 1),
    "metal": ((0.33, 0.33, 0.34), 1.0, 0.24, None, 1),
    "glass": ((0.0016, 0.0018, 0.0024), 0.0, 0.05, None, 1),
    "accent": ((0.80, 0.58, 0.33), 1.0, 0.20, None, 1),
    "glow": ((0.0, 0.0, 0.0), 0.0, 0.5, (0.27, 0.79, 1.0), 2.2),
}
# A coat of clear lacquer over the colour: (strength, roughness)
LACQUER = {"shell": (1.0, 0.04), "frame": (0.5, 0.10)}


class Writer:
    def __init__(self):
        self.bin = bytearray()      # compressed bytes
        self.fallback = 0           # length of the (absent) uncompressed buffer
        self.views, self.accessors = [], []

    def _pad(self):
        while len(self.bin) % 4:
            self.bin.append(0)

    def vertices(self, a, ctype, kind, normalized=False, minmax=False):
        a = np.ascontiguousarray(a)
        stride = a.dtype.itemsize * a.shape[1]
        if stride % 4:
            raise ValueError("vertex stride must be a multiple of 4")
        lib, vp = meshopt(), ctypes.c_void_p
        n = ctypes.c_size_t(len(a))
        cap = lib.meshopt_encodeVertexBufferBound(n, ctypes.c_size_t(stride))
        out = np.empty(cap, np.uint8)
        size = lib.meshopt_encodeVertexBuffer(out.ctypes.data_as(vp), ctypes.c_size_t(cap), a.ctypes.data_as(vp), n,
                                              ctypes.c_size_t(stride))
        acc = self._view(out[:size].tobytes(), a.nbytes, len(a), stride, "ATTRIBUTES", ctype, kind, 34962)
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
        return len(self.accessors) - 1

    def indices(self, tri, count):
        lib, vp = meshopt(), ctypes.c_void_p
        idx = np.ascontiguousarray(tri.reshape(-1), np.uint32)
        cap = lib.meshopt_encodeIndexBufferBound(ctypes.c_size_t(len(idx)), ctypes.c_size_t(count))
        out = np.empty(cap, np.uint8)
        size = lib.meshopt_encodeIndexBuffer(out.ctypes.data_as(vp), ctypes.c_size_t(cap), idx.ctypes.data_as(vp),
                                             ctypes.c_size_t(len(idx)))
        self._view(out[:size].tobytes(), len(idx) * 4, len(idx), 4, "TRIANGLES", 5125, "SCALAR", 34963, stride=False)
        return len(self.accessors) - 1

    def _view(self, data, raw, count, stride_bytes, mode, ctype, kind, target, stride=True):
        self._pad()
        off = len(self.bin)
        self.bin += data
        v = {"buffer": 1, "byteOffset": self.fallback, "byteLength": raw, "target": target,
             "extensions": {"EXT_meshopt_compression": {"buffer": 0, "byteOffset": off, "byteLength": len(data),
                                                        "byteStride": stride_bytes, "count": count, "mode": mode}}}
        if stride:
            v["byteStride"] = stride_bytes
        self.fallback += (raw + 3) & ~3
        self.views.append(v)
        acc = {"bufferView": len(self.views) - 1, "componentType": ctype, "count": count, "type": kind}
        self.accessors.append(acc)
        return acc

    def plain(self, a, kind):
        self._pad()
        a = np.ascontiguousarray(a, np.float32)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": a.nbytes})
        self.bin += a.tobytes()
        self.accessors.append({"bufferView": len(self.views) - 1, "componentType": 5126, "count": len(a), "type": kind})
        return len(self.accessors) - 1


def quantized(pos, step=2.0 ** -14):
    """Floats on a grid of 1/16384 m compress well and stay plain float32 in the file."""
    return (np.round(pos / step) * step).astype(np.float32)


def reorder(tri, count):
    """Vertices in the order the triangles use them; returns new triangles and the old index of each."""
    flat = tri.reshape(-1)
    _, first = np.unique(flat, return_index=True)
    order = flat[np.sort(first)]
    new = np.full(count, -1)
    new[order] = np.arange(len(order))
    return new[tri], order


def triangle_order(pos, tri):
    """Neighbouring triangles next to each other (Morton order of the centres)."""
    c = pos[tri].mean(1)
    c = ((c - c.min(0)) / (np.ptp(c, axis=0).max() + 1e-9) * 1023).astype(np.int64)
    key = np.zeros(len(c), np.int64)
    for b in range(10):
        for a in range(3):
            key |= ((c[:, a] >> b) & 1) << (3 * b + a)
    return tri[np.argsort(key, kind="stable")]


def main(src, dst):
    D = np.load(src)
    rig = R.Rig()
    names = sorted({k.split("/")[0] for k in D.files})
    w = Writer()
    prims, materials = [], []
    total = [0, 0]
    for mi, (mat, (col, metal, rough, emis, strength)) in enumerate(MATERIALS.items()):
        P, N, B, W, F, base = [], [], [], [], [], 0
        for n in names:
            if str(D[n + "/mat"]) != mat:
                continue
            P.append(D[n + "/pos"]); N.append(D[n + "/nrm"]); B.append(D[n + "/bone"]); W.append(D[n + "/weight"])
            F.append(triangle_order(P[-1], D[n + "/tri"]) + base)
            base += len(P[-1])
        pos, nrm, bone, weight, tri = map(np.concatenate, (P, N, B, W, F))
        tri, order = reorder(tri, len(pos))
        pos, nrm, bone, weight = pos[order], nrm[order], bone[order], weight[order]
        q = np.round(weight * 255).astype(int)
        q[np.arange(len(q)), q.argmax(1)] += 255 - q.sum(1)
        bone = np.where(q > 0, bone, 0)
        n16 = np.zeros((len(nrm), 4), np.int16)
        n16[:, :3] = (np.round(nrm / np.linalg.norm(nrm, axis=1, keepdims=True) * 511) * 64).clip(-32767, 32767)
        m = {"name": mat, "pbrMetallicRoughness": {"baseColorFactor": [*col, 1.0], "metallicFactor": metal, "roughnessFactor": rough}}
        if emis:
            m["emissiveFactor"] = list(emis)
            m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        if mat in LACQUER:
            coat, coat_rough = LACQUER[mat]
            m.setdefault("extensions", {})["KHR_materials_clearcoat"] = {"clearcoatFactor": coat, "clearcoatRoughnessFactor": coat_rough}
        materials.append(m)
        prims.append({"attributes": {
            "POSITION": w.vertices(quantized(pos), 5126, "VEC3", minmax=True),
            "NORMAL": w.vertices(n16, 5122, "VEC3", normalized=True),
            "JOINTS_0": w.vertices(bone.astype(np.uint8), 5121, "VEC4"),
            "WEIGHTS_0": w.vertices(q.astype(np.uint8), 5121, "VEC4", normalized=True)},
            "indices": w.indices(tri, len(pos)), "material": mi})
        total[0] += len(tri)
        total[1] += len(pos)

    t, q = rig.local()
    nodes = []
    for i, n in enumerate(rig.names):
        kids = [int(k) for k in np.flatnonzero(rig.parent == i)]
        d = {"name": n, "translation": t[i].round(6).tolist(), "rotation": [round(float(v), 7) for v in (q[i][1], q[i][2], q[i][3], q[i][0])]}
        if kids:
            d["children"] = kids
        nodes.append(d)
    ibm = np.zeros((len(nodes), 4, 4), np.float32)
    for i in range(len(nodes)):
        ibm[i, :3, :3] = rig.rot[i].T
        ibm[i, :3, 3] = -rig.rot[i].T @ rig.head[i]
        ibm[i, 3, 3] = 1
    ib = w.plain(ibm.transpose(0, 2, 1).reshape(-1, 16), "MAT4")
    body = len(nodes)
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})

    used = ["EXT_meshopt_compression", "KHR_mesh_quantization", "KHR_materials_emissive_strength", "KHR_materials_clearcoat"]
    doc = {
        "asset": {"version": "2.0", "generator": "threepp scripts/humanoid", "copyright": "threepp contributors, MIT licence"},
        "extensionsUsed": used, "extensionsRequired": used[:2],
        "scene": 0, "scenes": [{"name": "Humanoid", "nodes": [0, body]}], "nodes": nodes,
        "meshes": [{"name": "Body", "primitives": prims}], "materials": materials,
        "skins": [{"joints": list(range(body)), "inverseBindMatrices": ib, "skeleton": 0}],
        "accessors": w.accessors, "bufferViews": w.views,
        "buffers": [{"byteLength": len(w.bin)},
                    {"byteLength": w.fallback, "extensions": {"EXT_meshopt_compression": {"fallback": True}}}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    data = bytes(w.bin) + b"\0" * (-len(w.bin) % 4)
    doc_len = 12 + 8 + len(js) + 8 + len(data)
    with open(dst, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, doc_len) + struct.pack("<I4s", len(js), b"JSON") + js
                + struct.pack("<I4s", len(data), b"BIN\0") + data)
    print(f"{dst}: {doc_len / 1024:.0f} KB, {total[0]} triangles, {total[1]} vertices, {len(prims)} materials")


if __name__ == "__main__":
    main(*sys.argv[1:3])
