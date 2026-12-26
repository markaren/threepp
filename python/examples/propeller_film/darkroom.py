"""From light to picture. The renderer hands over what light reached the lens, and this is the lens and the film:
flare, the red halo round what is very bright, a film's curve with its long shoulder, grain.

The renderer's frames have 8 bits. Its Reinhard curve, c / (1 + c), can be undone exactly, so the pictures a
frame is the mean of are added up as light, and the curve that is seen is laid on once, after that."""

from __future__ import annotations

import cv2
import numpy as np

# Rec. 709 light to the inks of the film and back: Rec. 2020, then the inset of AgX, which lets strong colours
# pale as they brighten instead of clipping one channel at a time.
_INSET = np.array([[.856627153, .095121241, .048251606], [.137318973, .761241991, .101439036], [.111898213, .076799419, .811302368]])
_WIDE = np.array([[.6274, .3293, .0433], [.0691, .9195, .0113], [.0164, .0880, .8956]])
TO_FILM = (_INSET @ _WIDE).astype(np.float32)
FROM_FILM = np.linalg.inv(TO_FILM).astype(np.float32)
LUMA = np.float32([.2126, .7152, .0722])

_v = np.arange(256) / 255.0
_l = np.minimum(np.where(_v <= .04045, _v / 12.92, ((_v + .055) / 1.055) ** 2.4), .988)
UNDO = (_l / (1 - _l)).astype(np.float32)
UNDO[254:] = 110.0, 220.0  # the arc: past what 8 bits can tell apart

E0, E1, STEPS = -14.0, 8.0, 1 << 15
PAPER = 1 << 14


def expose(renderer):
    """Sets a renderer up to hand over light, with no look of its own."""
    import threepp as tp
    r = renderer
    r.tone_mapping, r.tone_mapping_exposure = tp.ToneMapping.Reinhard, 1.0
    r.set_color_grade()
    r.set_white_balance(6500, 0)
    r.set_sensor_noise(False)
    r.set_lens_softness(False)
    r.set_vignetting(False)
    r.sharpen_strength = 0.0
    r.bloom_intensity = 0.0


def light(pixels):
    """8-bit frame to scene light, (H, W, 3) float32."""
    return cv2.LUT(np.ascontiguousarray(pixels), UNDO)


class Darkroom:
    """``develop(light, seed)`` gives the picture. Safe to call from several threads."""

    def __init__(self, size, ev=1.90, wb=(0.945, 1.0, 1.07), contrast=2.2, toe=2.2, shoulder=8.0, grey=0.44, black=0.0,
                 sat=1.08, flare=0.022, halo=0.006, soft=0.55, vignette=0.22, grain=0.007, white=0.965):
        self.w, self.h = size
        self.u = self.h / 1080
        self.gain, self.sat, self.flare, self.halo, self.soft, self.grain = np.float32(wb) * ev, sat, flare, halo, soft, grain
        y, x = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        r2 = ((x - self.w / 2) ** 2 + (y - self.h / 2) ** 2) / ((self.w / 2) ** 2 + (self.h / 2) ** 2)
        self.fall = (1 / (1 + vignette * r2) ** 2)[..., None] * self.gain

        # Exposure in stops to density: a sigmoid through mid-grey whose toe and shoulder bend on their own.
        e = np.linspace(E0, E1, STEPS) - np.log2(0.18)
        k = 0.125 * contrast
        up = (1 - grey) * (1 - (1 + k * e.clip(0) / (1 - grey) / shoulder) ** -shoulder)
        down = grey * (1 - (1 + k * (-e).clip(0) / grey / toe) ** -toe)
        self.curve = np.minimum((np.where(e >= 0, grey + up, grey - down) * (1 - black) + black) / white, 1).astype(np.float32)
        self.ink = (np.linspace(0, 1, PAPER) ** 2.2).astype(np.float32)
        z = np.linspace(0, 1, PAPER)
        s = np.where(z <= .0031308, 12.92 * z, 1.055 * np.maximum(z, 1e-9) ** (1 / 2.4) - .055)
        self.paper = (s * 255).astype(np.float32)

        # One plate of grain, laid down a new way for each frame.
        rng = np.random.default_rng(5)
        H, W = self.h + 512, self.w + 512
        n = 0.45 * rng.standard_normal((H, W, 3), np.float32) + 0.89 * rng.standard_normal((H, W, 1), np.float32)
        n = cv2.GaussianBlur(n, (0, 0), max(0.62 * self.u, 0.35))
        self.plate = n / n.std()

    def _spread(self, small, sigma):
        """A wide blur of a small copy, on a smaller one still."""
        k = max(1, int(sigma / 2.5))
        h, w = small.shape[:2]
        y = cv2.resize(small, (max(w // k, 8), max(h // k, 8)), interpolation=cv2.INTER_AREA) if k > 1 else small
        y = cv2.GaussianBlur(y, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
        return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else y

    def develop(self, x, seed=0):
        u, size = self.u, (self.w, self.h)
        x = x * self.fall
        if self.flare or self.halo:
            quarter = cv2.resize(np.minimum(x, 220.0), (self.w // 4, self.h // 4), interpolation=cv2.INTER_AREA)
            b = np.maximum(quarter - 1.2, 0)
            g = self.flare * (.42 * cv2.GaussianBlur(quarter, (0, 0), .75 * u) + .28 * self._spread(quarter, 3 * u)
                              + .18 * self._spread(quarter, 12 * u) + .12 * self._spread(quarter, 47.5 * u))
            g += self.halo * (cv2.GaussianBlur(b, (0, 0), 1.75 * u) * np.float32([1, .30, .06]) + .5 * self._spread(b, 5.5 * u) * np.float32([1, .22, .03]))
            x *= 1 - self.flare
            x += cv2.resize(g, size, interpolation=cv2.INTER_CUBIC)
        if self.soft:
            x = cv2.GaussianBlur(x, (0, 0), self.soft * u)
        e = np.log2(np.maximum(cv2.transform(x, TO_FILM), 1e-9))
        v = self.curve[np.clip((e - E0) * ((STEPS - 1) / (E1 - E0)) + 0.5, 0, STEPS - 1).astype(np.int32)]
        if self.grain:
            rng = np.random.default_rng(1000 + seed)
            j, i = rng.integers(0, 512, 2)
            n = self.plate[j:j + self.h, i:i + self.w][::rng.choice((-1, 1)), ::rng.choice((-1, 1))]
            v = v + 0.9 * self.grain * n * (4 * v * (1 - v)) ** 0.6
        l = cv2.transform(v, LUMA[None])[..., None]
        v = l + (v - l) * np.float32(self.sat)
        z = cv2.transform(self.ink[np.clip(v * (PAPER - 1) + 0.5, 0, PAPER - 1).astype(np.int32)], FROM_FILM)
        return np.rint(self.paper[np.clip(z * (PAPER - 1) + 0.5, 0, PAPER - 1).astype(np.int32)]).astype(np.uint8)


# --------------------------------------------------------------------------- #
# The negative, kept so that the look can be changed without rendering again
# --------------------------------------------------------------------------- #

LOW, HIGH = -12.0, 8.0  # stops


def keep(path, x):
    """Light as 16 bits of log2, in a PNG."""
    e = np.log2(np.maximum(x, 2.0 ** LOW))
    cv2.imwrite(str(path), np.rint(np.clip((e - LOW) / (HIGH - LOW), 0, 1) * 65535).astype(np.uint16)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


def fetch(path):
    v = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    return np.exp2(v * np.float32((HIGH - LOW) / 65535) + np.float32(LOW))
