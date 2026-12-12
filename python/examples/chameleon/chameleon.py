"""The assembled animal: one skinned mesh, two eye turrets with wet eyeballs in them, and its colours."""
from __future__ import annotations

import numpy as np
import threepp as tp

import anatomy as A
import rig
import sculpt
import skin


def eyeball():
    """A dark wet ball with a thin gold ring round the pupil, gaze along +z."""
    nu, nv = 48, 40
    th = np.linspace(0, np.pi * 0.62, nv)
    ph = np.linspace(0, 2 * np.pi, nu)
    T, P = np.meshgrid(th, ph, indexing="ij")
    n = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    i = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
    f = np.concatenate([np.stack([i, i + nu, i + 1], 1), np.stack([i + 1, i + nu, i + nu + 1], 1)])
    deg = np.degrees(T).ravel()
    ring = np.exp(-((deg - 27) / 5.5) ** 2)[:, None]
    c = np.array([0.0035, 0.003, 0.003]) + ring * np.array([0.62, 0.34, 0.06]) + np.clip((deg - 34) / 12, 0, 1)[:, None] * np.array([0.05, 0.024, 0.008])
    p = n * 0.050 + (0, 0, 0.170)
    return dict(v=p.astype(np.float32), n=n.astype(np.float32), c=c.astype(np.float32), f=f.astype(np.int32))


class Chameleon:
    def __init__(self, scene, voxel=0.0042, mood="calm"):
        data = sculpt.load(voxel)
        b = data["body"]
        self.skin = skin.Skin(mood)
        index, weight = rig.weights(b["pivot"], b["part"])
        g = tp.BufferGeometry()
        for k, name in (("v", "position"), ("n", "normal"), ("uv", "uv"), ("c", "color")):
            g.set_attribute(name, b[k])
        g.set_attribute("skinIndex", index)
        g.set_attribute("skinWeight", weight)
        g.set_index(b["f"].astype(np.uint32).reshape(-1))
        self.bones = []
        for R, o in rig.bind():
            bone = tp.Bone()
            bone.position.set(*[float(x) for x in o])
            bone.quaternion.set(*[float(x) for x in rig.quat(R)])
            scene.add(bone)
            bone.update_matrix_world(True)
            self.bones.append(bone)
        self.skeleton = tp.Skeleton(self.bones)
        self.body = tp.SkinnedMesh(g, self.skin.material)
        self.body.cast_shadow = self.body.receive_shadow = True
        self.body.frustum_culled = False
        scene.add(self.body)
        self.body.bind(self.skeleton, tp.Matrix4())

        t = data["turret"]
        tg = tp.BufferGeometry()
        for k, name in (("v", "position"), ("n", "normal"), ("uv", "uv"), ("c", "color")):
            tg.set_attribute(name, t[k])
        tg.set_index(t["f"].astype(np.uint32).reshape(-1))
        e = eyeball()
        eg = tp.BufferGeometry()
        for k, name in (("v", "position"), ("n", "normal"), ("c", "color")):
            eg.set_attribute(name, e[k])
        eg.set_index(e["f"].astype(np.uint32).reshape(-1))
        wet = tp.MeshPhysicalMaterial()
        wet.vertex_colors = True
        wet.roughness = 0.04
        wet.clearcoat = 1.0
        wet.clearcoat_roughness = 0.02
        wet.env_map_intensity = 2.2
        self.eyes = []
        for side in (1, -1):
            o = tp.Group()
            for geo, mat in ((tg, self.skin.material), (eg, wet)):
                m = tp.Mesh(geo, mat)
                m.cast_shadow = m.receive_shadow = True
                m.frustum_culled = False
                o.add(m)
            scene.add(o)
            self.eyes.append((side, o))
        self.eye_bind = [np.array(A.EYE) * (1, 1, s) - rig.bind()[rig.HEAD][1] for s in (1, -1)]
        self.frames = None

    def pose(self, p: rig.Pose, branch):
        self.frames = rig.solve(p, branch)
        for bone, (R, o, s) in zip(self.bones, self.frames):
            bone.position.set(*[float(x) for x in o])
            bone.quaternion.set(*[float(x) for x in rig.quat(R)])
            bone.scale.set(*[float(x) for x in s])
        R, o, _ = self.frames[rig.HEAD]
        for (side, obj), at, (f, u) in zip(self.eyes, self.eye_bind, p.gaze):
            obj.position.set(*[float(x) for x in o + R @ at])
            obj.quaternion.set(*[float(x) for x in rig.quat(R @ rig.gaze_matrix(side, f, u))])

    def gaze_at(self, target, frames=None):
        """(forward, up) degrees for each eye to look at a point, held to what the sockets allow."""
        R, o, _ = (frames or self.frames)[rig.HEAD]
        out = []
        for (side, _), at in zip(self.eyes, self.eye_bind):
            d = R.T @ (np.asarray(target, float) - o) - at
            d /= np.linalg.norm(d)
            f = np.degrees(np.arctan2(d[0], side * d[2]))
            f = f if abs(f) <= 110 else np.sign(f) * 110
            out.append((float(np.clip(f, -48, 62)), float(np.clip(np.degrees(np.arcsin(d[1])), -42, 46))))
        return tuple(out)
