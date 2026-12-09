"""A small binary glTF writer: skinned meshes, sparse morph targets, textures, animation."""
from __future__ import annotations

import io
import json
import struct

import numpy as np
from PIL import Image

FLOAT, U8, U16, U32 = 5126, 5121, 5123, 5125
_DTYPE = {FLOAT: np.float32, U8: np.uint8, U16: np.uint16, U32: np.uint32}
_TYPE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


class GLB:
    def __init__(self):
        self.bin = bytearray()
        self.doc = dict(asset=dict(version="2.0", generator="scripts/eagle"), scene=0, scenes=[dict(nodes=[])],
                        nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[], accessors=[],
                        bufferViews=[], skins=[], animations=[])
        self.used = set()

    # ---- raw data
    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target:
            v["target"] = target
        self.bin.extend(data)
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, array, comp=FLOAT, normalized=False, minmax=False, target=None):
        a = np.ascontiguousarray(array, _DTYPE[comp])
        if a.ndim == 1:
            a = a[:, None]
        acc = dict(bufferView=self.view(a.tobytes(), target), componentType=comp, count=len(a), type=_TYPE[a.shape[1]])
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = np.atleast_1d(a.min(0)).tolist()
            acc["max"] = np.atleast_1d(a.max(0)).tolist()
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def sparse(self, count, index, values):
        """A VEC3 accessor of zeros except at `index`."""
        v = np.ascontiguousarray(values, np.float32)
        if len(index) == 0:  # glTF wants at least one entry
            index = np.array([0])
            v = np.zeros((1, 3), np.float32)
        lo = np.minimum(v.min(0), 0.0).tolist()
        hi = np.maximum(v.max(0), 0.0).tolist()
        acc = dict(componentType=FLOAT, count=int(count), type="VEC3", min=lo, max=hi,
                   sparse=dict(count=int(len(index)),
                               indices=dict(bufferView=self.view(np.ascontiguousarray(index, np.uint32).tobytes()),
                                            componentType=U32),
                               values=dict(bufferView=self.view(v.tobytes()))))
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    # ---- textures and materials
    def texture(self, rgb, jpeg=False, quality=94, repeat=True):
        buf = io.BytesIO()
        img = Image.fromarray(rgb)
        if jpeg:
            img.save(buf, "JPEG", quality=quality, subsampling=0)
        else:
            img.save(buf, "PNG", compress_level=4)
        self.doc["images"].append(dict(bufferView=self.view(buf.getvalue()), mimeType="image/jpeg" if jpeg else "image/png"))
        wrap = 10497 if repeat else 33071
        self.doc["samplers"].append(dict(magFilter=9729, minFilter=9987, wrapS=wrap, wrapT=wrap))
        self.doc["textures"].append(dict(source=len(self.doc["images"]) - 1, sampler=len(self.doc["samplers"]) - 1))
        return len(self.doc["textures"]) - 1

    def material(self, name, color=(1, 1, 1), roughness=0.5, metallic=0.0, albedo=None, normal=None,
                 normal_scale=1.0, rough_map=None, double=False, specular=None, specular_color=None,
                 sheen=None, clearcoat=None, extras=None, alpha_cutoff=None):
        pbr = dict(baseColorFactor=[min(float(color[0]), 1.0), min(float(color[1]), 1.0), min(float(color[2]), 1.0), 1.0],
                   roughnessFactor=float(roughness), metallicFactor=float(metallic))
        if albedo is not None:
            pbr["baseColorTexture"] = dict(index=albedo)
        if rough_map is not None:
            pbr["metallicRoughnessTexture"] = dict(index=rough_map)
        m = dict(name=name, pbrMetallicRoughness=pbr, doubleSided=bool(double))
        if normal is not None:
            m["normalTexture"] = dict(index=normal, scale=float(normal_scale))
        ext = {}
        if specular is not None or specular_color is not None:
            s = {}
            if specular is not None:
                s["specularFactor"] = float(specular)
            if specular_color is not None:
                s["specularColorFactor"] = [float(v) for v in specular_color]
            ext["KHR_materials_specular"] = s
        if sheen is not None:
            ext["KHR_materials_sheen"] = dict(sheenColorFactor=[float(v) for v in sheen[0]], sheenRoughnessFactor=float(sheen[1]))
        if clearcoat is not None:
            ext["KHR_materials_clearcoat"] = dict(clearcoatFactor=float(clearcoat[0]), clearcoatRoughnessFactor=float(clearcoat[1]))
        if ext:
            m["extensions"] = ext
            self.used.update(ext)
        if extras:
            m["extras"] = extras
        if alpha_cutoff is not None:
            m["alphaMode"] = "MASK"
            m["alphaCutoff"] = float(alpha_cutoff)
        self.doc["materials"].append(m)
        return len(self.doc["materials"]) - 1

    # ---- meshes, nodes, skins, animation
    def primitive(self, P, N, tri, material, uv=None, color=None, joints=None, weights=None, morphs=None):
        attr = dict(POSITION=self.accessor(P, minmax=True, target=34962), NORMAL=self.accessor(N, target=34962))
        if uv is not None:
            attr["TEXCOORD_0"] = self.accessor(uv, target=34962)
        if color is not None:
            c = np.ones((len(P), 4), np.float32)
            c[:, :3] = np.clip(color, 0, 1)
            attr["COLOR_0"] = self.accessor(np.round(c * 65535.0), U16, normalized=True, target=34962)
        if joints is not None:
            attr["JOINTS_0"] = self.accessor(joints, U8, target=34962)
            attr["WEIGHTS_0"] = self.accessor(weights, target=34962)
        prim = dict(attributes=attr, indices=self.accessor(np.asarray(tri).reshape(-1), U32, target=34963),
                    material=material)
        if morphs:
            targets = []
            for dP, dN in morphs:
                moved = np.nonzero((np.abs(dP).max(1) > 2e-6) | (np.abs(dN).max(1) > 2e-3))[0]
                targets.append(dict(POSITION=self.sparse(len(P), moved, dP[moved]),
                                    NORMAL=self.sparse(len(P), moved, dN[moved])))
            prim["targets"] = targets
        return prim

    def mesh(self, name, primitives, target_names=None):
        m = dict(name=name, primitives=primitives)
        if target_names:
            m["weights"] = [0.0] * len(target_names)
            m["extras"] = dict(targetNames=list(target_names))
        self.doc["meshes"].append(m)
        return len(self.doc["meshes"]) - 1

    def node(self, name, translation=None, mesh=None, skin=None, parent=None):
        n = dict(name=name)
        if translation is not None:
            n["translation"] = [float(v) for v in translation]
        if mesh is not None:
            n["mesh"] = mesh
        if skin is not None:
            n["skin"] = skin
        self.doc["nodes"].append(n)
        i = len(self.doc["nodes"]) - 1
        if parent is None:
            self.doc["scenes"][0]["nodes"].append(i)
        else:
            self.doc["nodes"][parent].setdefault("children", []).append(i)
        return i

    def skin(self, joint_nodes, world_positions, skeleton=None):
        """Bind pose with every joint axis-aligned: the inverse is a translation."""
        ibm = np.tile(np.eye(4, dtype=np.float32), (len(joint_nodes), 1, 1))
        ibm[:, 3, :3] = -np.asarray(world_positions, np.float32)  # column major
        s = dict(joints=[int(j) for j in joint_nodes], inverseBindMatrices=self.accessor(ibm.reshape(len(joint_nodes), 16)))
        if skeleton is not None:
            s["skeleton"] = skeleton
        self.doc["skins"].append(s)
        return len(self.doc["skins"]) - 1

    def animation(self, name, times, channels):
        """channels: (node, path, values) with values per time step ('weights': (steps, targets))."""
        t = self.accessor(np.asarray(times, np.float32), minmax=True)
        samplers, out = [], []
        for node, path, values in channels:
            v = np.asarray(values, np.float32)
            if path == "weights":
                v = v.reshape(-1)
            samplers.append(dict(input=t, output=self.accessor(v), interpolation="LINEAR"))
            out.append(dict(sampler=len(samplers) - 1, target=dict(node=int(node), path=path)))
        self.doc["animations"].append(dict(name=name, samplers=samplers, channels=out))

    def save(self, path):
        doc = {k: v for k, v in self.doc.items() if not (isinstance(v, list) and not v)}
        while len(self.bin) % 4:
            self.bin.append(0)
        doc["buffers"] = [dict(byteLength=len(self.bin))]
        if self.used:
            doc["extensionsUsed"] = sorted(self.used)
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(self.bin)))
            f.write(struct.pack("<I4s", len(js), b"JSON"))
            f.write(js)
            f.write(struct.pack("<I4s", len(self.bin), b"BIN\0"))
            f.write(bytes(self.bin))
