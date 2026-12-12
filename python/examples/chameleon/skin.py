"""Colour. Every vertex knows its kind of skin and its place along the body; a moods x places texture turns that into a
colour. Changing mood rewrites a 256 x 128 texture, not the mesh, so a wave of colour can run down the animal live."""
from __future__ import annotations

import numpy as np
import threepp as tp

from sculpt import KINDS

W, H = 256, 128

# per kind: the colours at w = 0, 0.5 and 1 (sRGB hex)
MOODS = {
    "calm": dict(
        flank=("a3cf4c", "5fc46e", "2ba676", "1c7f72", "124a3c", "0a1d17"), stripe=("74c8ae", "b4e2d6", "d8efe6", "9fd6d8"), belly=("8fd0a8", "74bf95", "a9dcb6"),
        limb=("2c9270", "46b586", "86cf74"), casque=("2f9478", "58b08a", "9ab36a"), cheek=("279a72", "4fb060", "86b94a", "c0b23a"),
        spot=("a8330f", "d2551b", "e2822f"), lip=("b5cf62", "e4e6a2", "f6f1cf"), turret=("3a9468", "7c7a3e", "9c3d1a"),
        spine=("24483a", "5c9a74", "b4cf9c"), claw=("2b231f", "4b3f36", "6f6152"), sole=("a99a80", "c2b598", "d6cbb0"),
        ridge=("57504a", "7d7566", "93a184"), throat=("3aa883", "6fc79c", "b2e3bd")),
    "fire": dict(
        flank=("f7cf3a", "f29a1c", "e25a14", "c22a16", "8c1018", "45070f"), stripe=("f3f7f2", "ffffff", "bfe3f4"), belly=("f3bd55", "f0a640", "f7d27c"),
        limb=("d63c12", "ea7a1a", "f3b531"), casque=("b52a14", "dc5a1c", "e99a2c"), cheek=("e8b722", "8fc636", "e6601c"),
        spot=("8c0c14", "b81a18", "d13a1a"), lip=("f4d878", "fff0c0", "fffbe8"), turret=("efcb33", "e2801f", "b81a16"),
        spine=("7a2a18", "c4592a", "efb054"), claw=("2b1c17", "4b332a", "705544"), sole=("c79a6c", "dab184", "e6c8a0"),
        ridge=("6a2219", "9a3f26", "c8703a"), throat=("f2a42c", "f7c850", "fbe08a")),
    "blue": dict(
        flank=("7fe0c0", "46c6d4", "2c92cc", "2560b0", "25307e", "14123f"), stripe=("eaf6ff", "ffffff", "b8dcff"), belly=("8fdcdc", "72c4d6", "b4ecdf"),
        limb=("2468b4", "3496cc", "58ccc4"), casque=("2a56a8", "3f88c8", "62c0b8"), cheek=("2fa6b4", "4ccf9c", "a4dc5a"),
        spot=("b01c3a", "dc3c3a", "ee7a4a"), lip=("dfe88a", "f6f4be", "fffde8"), turret=("3fb6c4", "5a78b4", "c43444"),
        spine=("2c3c74", "5a80b4", "a4d0dc"), claw=("20242c", "3a424c", "5c6670"), sole=("9aa0a8", "b4bac0", "ccd2d4"),
        ridge=("3c3a66", "5c5c90", "8c90bc"), throat=("3cb4c8", "74d4cc", "bcf0dc")),
    "dark": dict(
        flank=("5c5a36", "4a4a30", "3c3a28", "2e2c20", "1a1814", "0c0a09"), stripe=("8e8a70", "a39e82", "7c7862"), belly=("565238", "4a4632", "666040"),
        limb=("302c20", "403a28", "565034"), casque=("2a2620", "3c362a", "524a36"), cheek=("3a3826", "4c4a2e", "66603a"),
        spot=("3c1c12", "54281a", "6a3a24"), lip=("7a7652", "908c66", "a8a47e"), turret=("4a4630", "3e3424", "4c2616"),
        spine=("1c1a16", "34302a", "504a3e"), claw=("14100e", "28221e", "40382f"), sole=("5c5444", "6e6552", "80765f"),
        ridge=("241c1a", "3a2e2a", "52443c"), throat=("3c3a28", "504c34", "6a6444")),
}
ORDER = ("flank", "stripe", "belly", "limb", "casque", "cheek", "spot", "lip", "turret", "spine", "claw", "sole", "ridge", "throat")


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _row(mood):
    """One mood as a row of W linear colours."""
    out = np.zeros((W, 3))
    n = W // KINDS
    w = (np.arange(n) + 0.5) / n
    w = np.clip((w - 0.06) / 0.88, 0, 1)
    for k, name in enumerate(ORDER):
        stops = to_linear([[int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] for h in MOODS[mood][name]])
        out[k * n:(k + 1) * n] = np.stack([np.interp(w, np.linspace(0, 1, len(stops)), stops[:, j]) for j in range(3)], 1)
    return out


ROWS = {m: _row(m) for m in MOODS}


def texels(weights) -> np.ndarray:
    """weights: {mood: array(H) or number}, normalised here -> (H, W, 4) uint8, v = 0 at the tail tip."""
    total = np.zeros((H, 1, 1))
    img = np.zeros((H, W, 3))
    for mood, w in weights.items():
        w = np.broadcast_to(np.asarray(w, float), (H,)).reshape(H, 1, 1)
        img += w * ROWS[mood][None]
        total += w
    img = to_srgb(img / np.maximum(total, 1e-6))
    return np.dstack([(img * 255 + 0.5).astype(np.uint8), np.full((H, W), 255, np.uint8)])


class Skin:
    def __init__(self, mood="calm"):
        self.texture = tp.data_texture(np.ascontiguousarray(texels({mood: 1.0})), srgb=True)
        self.material = tp.MeshPhysicalMaterial()
        m = self.material
        m.map = self.texture
        m.vertex_colors = True
        m.roughness = 0.50
        m.metalness = 0.0
        m.specular_intensity = 0.75
        m.sheen_roughness = 0.5
        self.mood = mood

    def set(self, weights):
        self.texture.update_data(np.ascontiguousarray(texels(weights)))

    def wave(self, a, b, t, width=0.055):
        """The change from mood a to mood b, t in 0..1, running from the head to the tail."""
        v = (np.arange(H) + 0.5) / H
        front = 1.0 + width - t * (1.0 + 2 * width)          # v of the front, head first
        s = np.clip((v - front) / width + 0.5, 0, 1)
        s = s * s * (3 - 2 * s)
        self.set({a: 1 - s, b: s})
