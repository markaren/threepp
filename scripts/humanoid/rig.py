"""The humanoid's skeleton: 53 bones, metres, glTF axes (+X the character's left, +Y up, +Z forward).

Bone names are the common game-engine ones (pelvis, spine_01, upperarm_l, ...). Lengths, joints and
axes are all defined here.

The modelling pose stands straight, arms 45 degrees down with the palms towards the thighs, legs
vertical, feet and fingers straight. It is the bind pose of the mesh.
"""
import math

import numpy as np

S45 = math.sqrt(0.5)


def _n(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- limb frames used for modelling
# A limb frame is (origin, U, V, W): V runs down the limb, W points forward, U = outwards.

ARM_DIR = np.array([S45, -S45, 0.0])
ARM_OUT = np.array([S45, S45, 0.0])
FWD = np.array([0.0, 0.0, 1.0])

SHOULDER = np.array([0.181, 1.420, -0.016])
UPPERARM, FOREARM, HAND = 0.282, 0.252, 0.095
ELBOW = SHOULDER + UPPERARM * ARM_DIR
WRIST = ELBOW + FOREARM * ARM_DIR

HIP = np.array([0.094, 0.945, -0.004])
KNEE = np.array([0.099, 0.515, 0.004])
ANKLE = np.array([0.102, 0.092, -0.020])
BALL = np.array([0.107, 0.024, 0.112])

# name: (sideways offset of the knuckle along W, distance from the wrist, three phalanx lengths)
FINGERS = {
    "index": (0.0300, 0.090, (0.040, 0.027, 0.024)),
    "middle": (0.0098, 0.094, (0.044, 0.030, 0.025)),
    "ring": (-0.0104, 0.090, (0.041, 0.028, 0.024)),
    "pinky": (-0.0300, 0.082, (0.033, 0.023, 0.021)),
}
THUMB_BASE = WRIST + 0.026 * ARM_DIR + 0.026 * FWD - 0.006 * ARM_OUT
THUMB_DIR = _n(0.74 * ARM_DIR + 0.64 * FWD - 0.20 * ARM_OUT)
THUMB = (0.040, 0.032, 0.026)


def joints():
    """Left side and centre: name -> (parent, head), in the modelling pose."""
    j = {}
    j["Root"] = (None, [0, 0, 0])
    j["pelvis"] = ("Root", [0, 0.985, -0.006])
    j["spine_01"] = ("pelvis", [0, 1.055, -0.004])
    j["spine_02"] = ("spine_01", [0, 1.140, -0.004])
    j["spine_03"] = ("spine_02", [0, 1.240, -0.010])
    j["neck_01"] = ("spine_03", [0, 1.492, -0.018])
    j["head"] = ("neck_01", [0, 1.547, -0.006])
    j["clavicle_l"] = ("spine_03", [0.028, 1.425, 0.000])
    j["upperarm_l"] = ("clavicle_l", SHOULDER)
    j["lowerarm_l"] = ("upperarm_l", ELBOW)
    j["hand_l"] = ("lowerarm_l", WRIST)
    for f, (side, dist, seg) in FINGERS.items():
        p = WRIST + dist * ARM_DIR + side * FWD
        parent = "hand_l"
        for i, length in enumerate(seg):
            j[f"{f}_0{i + 1}_l"] = (parent, p)
            parent = f"{f}_0{i + 1}_l"
            p = p + length * ARM_DIR
    p, parent = THUMB_BASE, "hand_l"
    for i, length in enumerate(THUMB):
        j[f"thumb_0{i + 1}_l"] = (parent, p)
        parent = f"thumb_0{i + 1}_l"
        p = p + length * THUMB_DIR
    j["thigh_l"] = ("pelvis", HIP)
    j["calf_l"] = ("thigh_l", KNEE)
    j["foot_l"] = ("calf_l", ANKLE)
    j["ball_l"] = ("foot_l", BALL)
    return {k: (p, np.asarray(h, float)) for k, (p, h) in j.items()}


# --------------------------------------------------------------------------------- rotations

def basis(direction, pole):
    """Columns (x, y, z): y = direction, z = pole made orthogonal to it, x = y cross z."""
    y = _n(direction)
    z = np.asarray(pole, float)
    z = _n(z - y * np.dot(z, y))
    return np.stack([np.cross(y, z), y, z], 1)


def q_from_mat(m):
    """(w, x, y, z), largest component positive."""
    k = np.array([[m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
                  [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
                  [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
                  [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)]]) / 3.0
    w, v = np.linalg.eigh(k)
    x, y, z, s = v[:, -1]
    q = np.array([s, x, y, z])
    return q if q[0] >= 0 else -q


class Rig:
    """names, parent (index or -1), head (B, 3), rot (B, 3, 3) world rotation in the modelling pose.

    A limb bone's y axis runs along the bone and its z axis points the way the joint folds; the bones
    of the trunk stand upright, z forward.
    """

    def __init__(self):
        J = joints()
        self.names, parents, heads = [], [], []
        for side in ("_l", "_r"):
            for n, (p, h) in J.items():
                if not n.endswith("_l"):
                    if side == "_r":
                        continue
                    self.names.append(n); parents.append(p); heads.append(h)
                    continue
                flip = (lambda b: b[:-2] + side if b.endswith("_l") else b)
                self.names.append(flip(n)); parents.append(flip(p)); heads.append(h * ([1, 1, 1] if side == "_l" else [-1, 1, 1]))
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parent = np.array([-1 if p is None else self.idx[p] for p in parents])
        self.head = np.stack(heads)
        self.rot = np.zeros((len(self.names), 3, 3))
        for i, n in enumerate(self.names):
            side = n[-2:] if n[-2:] in ("_l", "_r") else ""
            d, p = (np.asarray(v, float) * ([-1, 1, 1] if side == "_r" else [1, 1, 1]) for v in self._axes(n[:-2] if side else n))
            self.rot[i] = basis(d, p)

    @staticmethod
    def _axes(base):
        """(direction, pole) of a left or centre bone in the modelling pose."""
        if base in ("upperarm", "lowerarm", "hand"):
            return ARM_DIR, FWD
        if base == "clavicle":
            return [1.0, 0.0, 0.0], FWD
        if base.startswith(("index", "middle", "ring", "pinky")):
            return ARM_DIR, -ARM_OUT  # they curl towards the palm
        if base.startswith("thumb"):
            return THUMB_DIR, -ARM_OUT
        if base == "thigh":
            return KNEE - HIP, FWD
        if base == "calf":
            return ANKLE - KNEE, FWD
        if base in ("foot", "ball"):
            return FWD, [0.0, 1.0, 0.0]
        return [0.0, 1.0, 0.0], FWD

    def local(self):
        """Parent-relative translation (B, 3) and rotation quaternions (B, 4) of the modelling pose."""
        t, q = np.zeros((len(self.names), 3)), np.zeros((len(self.names), 4))
        for i, p in enumerate(self.parent):
            if p < 0:
                t[i], q[i] = self.head[i], q_from_mat(self.rot[i])
            else:
                t[i] = self.rot[p].T @ (self.head[i] - self.head[p])
                q[i] = q_from_mat(self.rot[p].T @ self.rot[i])
        return t, q

    def to_bone(self, bone, world):
        i = self.idx[bone]
        return (np.asarray(world) - self.head[i]) @ self.rot[i]


if __name__ == "__main__":
    r = Rig()
    t, q = r.local()
    for n, p, h, lt in zip(r.names, r.parent, r.head, t):
        print(f"{n:14s} {r.names[p] if p >= 0 else '-':12s} {h.round(3)} local {lt.round(3)} det {np.linalg.det(r.rot[r.idx[n]]):+.3f}")
