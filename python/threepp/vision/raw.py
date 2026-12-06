"""A simulated Bayer RAW, a bilinear demosaic baseline, sRGB transfer and PSNR.

A colour camera does not measure three colours per pixel. Each photosite sits under ONE
colour filter of a 2x2 mosaic (the Bayer pattern, e.g. RGGB: red top-left, green twice,
blue bottom-right), and the camera's image processor INTERPOLATES the two missing colours
at every pixel (demosaicing). Bilinear interpolation is the textbook baseline: fine on
smooth regions, visibly wrong on fine detail, where it produces false colours and
"zipper" edges. This module lets an exercise build that RAW from a rendered frame and
measure the damage.

What "simulated" means here, honestly
    The renderer's final colour frame is DISPLAY-REFERRED 8-bit: tone mapped, sRGB encoded,
    quantised to 256 levels. ``bayer_mosaic(..., linear=True)`` decodes the sRGB curve back
    to linear light and re-quantises to ``bits`` bits, but it cannot undo the tone mapping
    or recover the precision the 8-bit quantisation threw away (a 12-bit mosaic made this
    way still has at most 256 distinct levels per channel, unevenly spaced). Highlights
    clipped by the tone mapper stay clipped.

    Sensor noise: ``renderer.set_sensor_noise(...)`` adds shot, read, dark-current and PRNU
    noise in the sensor pass, independently for each colour channel of each pixel. Keeping
    one channel per pixel afterwards therefore gives one independent noise sample per
    photosite, which is statistically what a real mosaic has. (The noise was shaped for a
    full-colour pixel, then sRGB-encoded with the image, so its level at a given brightness
    follows the display curve rather than a raw sensor's linear response.)

    A TRUE RAW would need the renderer to write the scene-referred linear radiance through
    the colour filter spectra (the AOV path already reads float data; a linear HDR colour
    AOV with a per-photosite filter and noise before any tone mapping would be the
    ingredient), saved at the sensor's bit depth with its black level and white balance
    gains. Treat this module's output as a teaching model of the MOSAIC, not of a sensor's
    raw numbers.

Patterns
    The pattern string names the 2x2 tile row-major from the image's top-left pixel:
    'RGGB' = R at (0, 0), G at (0, 1), G at (1, 0), B at (1, 1). Also 'BGGR', 'GRBG',
    'GBRG'. (OpenCV's ``COLOR_Bayer*2RGB`` codes name the pattern by the SECOND row's
    second and third pixel, so its ``COLOR_BayerBG2RGB`` reads an 'RGGB' mosaic; check
    with a colour-coded image, as the tests here do.)
"""

from __future__ import annotations

import numpy as np

__all__ = ["PATTERNS", "srgb_to_linear", "linear_to_srgb", "bayer_mosaic", "bayer_masks",
           "demosaic_bilinear", "psnr", "zone_plate", "siemens_star"]

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
_CH = {"R": 0, "G": 1, "B": 2}


def srgb_to_linear(x) -> np.ndarray:
    """sRGB-encoded values in [0, 1] -> linear light in [0, 1] (IEC 61966-2-1 curve)."""
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x) -> np.ndarray:
    """Linear light in [0, 1] -> sRGB-encoded values in [0, 1]."""
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _as_unit(rgb) -> np.ndarray:
    a = np.asarray(rgb)
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    if np.issubdtype(a.dtype, np.integer):
        raise ValueError("pass uint8 (display-referred) or float in [0, 1]")
    return np.clip(a.astype(np.float64), 0.0, 1.0)


def bayer_masks(shape, pattern: str = "RGGB") -> np.ndarray:
    """(H, W) int array: which channel (0 = R, 1 = G, 2 = B) each photosite measures."""
    pattern = pattern.upper()
    if pattern not in PATTERNS:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    H, W = shape[:2]
    tile = np.array([[_CH[pattern[0]], _CH[pattern[1]]], [_CH[pattern[2]], _CH[pattern[3]]]])
    return np.tile(tile, ((H + 1) // 2, (W + 1) // 2))[:H, :W]


def bayer_mosaic(rgb, pattern: str = "RGGB", bits: int = 12, linear: bool = True) -> np.ndarray:
    """Sample a colour image through a Bayer filter. Returns an (H, W) uint16 mosaic.

    ``rgb``: (H, W, 3) uint8 (display-referred, as ``read_pixels`` returns) or float in
    [0, 1]. ``linear=True`` decodes sRGB to linear light first (a sensor counts photons,
    linearly); ``linear=False`` keeps the display encoding. Values are scaled to
    ``2**bits - 1`` and rounded.
    """
    x = _as_unit(rgb)
    if x.ndim != 3 or x.shape[2] < 3:
        raise ValueError("bayer_mosaic: expected an (H, W, 3) image")
    if linear:
        x = srgb_to_linear(x[:, :, :3])
    ch = bayer_masks(x.shape, pattern)
    v = np.take_along_axis(x[:, :, :3], ch[:, :, None], axis=2)[:, :, 0]
    full = (1 << int(bits)) - 1
    return np.round(v * full).astype(np.uint16)


def _conv3(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """3x3 correlation with reflect padding, vectorised (nine shifted adds)."""
    p = np.pad(a, 1, mode="reflect")
    H, W = a.shape
    out = np.zeros_like(a)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx] != 0:
                out += k[dy, dx] * p[dy:dy + H, dx:dx + W]
    return out


def demosaic_bilinear(raw, pattern: str = "RGGB", bits: int = 12) -> np.ndarray:
    """Bilinear demosaic of an (H, W) mosaic -> (H, W, 3) float64 in [0, 1] (same space as
    the mosaic: linear if it was made with ``linear=True``).

    Each missing colour is the mean of its nearest same-colour neighbours: green from the
    4 direct neighbours, red / blue from 2 or 4 neighbours. Implemented as normalised
    convolution (sum of known neighbours / count of known neighbours), which also handles
    the image border without special cases.
    """
    r = np.asarray(raw, np.float64) / ((1 << int(bits)) - 1)
    ch = bayer_masks(r.shape, pattern)
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float64) / 4.0
    out = np.empty(r.shape + (3,), np.float64)
    for c in range(3):
        m = (ch == c).astype(np.float64)
        num = _conv3(r * m, k)
        den = _conv3(m, k)
        est = num / np.maximum(den, 1e-12)
        out[:, :, c] = np.where(m > 0, r, est)
    return np.clip(out, 0.0, 1.0)


def psnr(a, b, peak: float = None) -> float:
    """Peak signal-to-noise ratio in dB. ``peak`` defaults to 255 for uint8 input, else 1."""
    a = np.asarray(a)
    b = np.asarray(b)
    if peak is None:
        peak = 255.0 if (a.dtype == np.uint8 and b.dtype == np.uint8) else 1.0
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(peak * peak / mse)


def zone_plate(size: int = 256, k: float = None) -> np.ndarray:
    """A grey circular zone plate (frequency rising to Nyquist at the edge), float (H, W, 3)
    in [0, 1]. The classic demosaic stress image: bilinear turns its rings into colour."""
    if k is None:
        k = np.pi / size
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    x -= size / 2
    y -= size / 2
    v = 0.5 + 0.5 * np.cos(k * (x * x + y * y))
    return np.repeat(v[:, :, None], 3, axis=2)


def siemens_star(size: int = 256, spokes: int = 36) -> np.ndarray:
    """A grey Siemens star (black/white wedges), float (H, W, 3) in [0, 1]."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    a = np.arctan2(y - size / 2 + 0.5, x - size / 2 + 0.5)
    v = (np.sin(spokes * a) > 0).astype(np.float64)
    return np.repeat(v[:, :, None], 3, axis=2)
