"""threepp.vision.raw: sRGB transfer round trip, mosaic sample positions for all four Bayer
patterns on a colour-coded image, bilinear demosaic is near-lossless on a smooth gradient
(> 40 dB) and measurably worse (false colour) on a zone plate and a Siemens star, and the
pattern naming agrees with OpenCV's Bayer codes (when cv2 is installed)."""
import numpy as np
import pytest

from threepp.vision import raw


def test_srgb_round_trip():
    x = np.linspace(0, 1, 1001)
    assert np.allclose(raw.linear_to_srgb(raw.srgb_to_linear(x)), x, atol=1e-12)
    assert raw.srgb_to_linear(0.5) == pytest.approx(0.21404, abs=1e-5)
    assert raw.srgb_to_linear(1.0) == pytest.approx(1.0)


@pytest.mark.parametrize("pattern", raw.PATTERNS)
def test_mosaic_samples_the_right_channel(pattern):
    """A colour-coded image (R = 10, G = 20, B = 30 everywhere, display encoding kept) must
    give each photosite exactly its own filter's value, in the documented tile order."""
    img = np.zeros((6, 8, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 10, 20, 30
    m = raw.bayer_mosaic(img, pattern, bits=8, linear=False)
    assert m.dtype == np.uint16 and m.shape == (6, 8)
    code = {"R": 10, "G": 20, "B": 30}
    tile = np.array([[code[pattern[0]], code[pattern[1]]], [code[pattern[2]], code[pattern[3]]]])
    assert np.array_equal(m, np.tile(tile, (3, 4)))
    # The mask agrees, including odd sizes.
    ch = raw.bayer_masks((5, 7), pattern)
    assert ch.shape == (5, 7) and ch[0, 0] == "RGB".index(pattern[0]) and ch[1, 1] == "RGB".index(pattern[3])


def test_mosaic_linear_and_bits():
    img = np.full((2, 2, 3), 255, np.uint8)
    assert raw.bayer_mosaic(img, bits=12).max() == 4095
    img[:] = 128
    v = raw.bayer_mosaic(img, bits=12, linear=True)[0, 0]
    assert v == round(raw.srgb_to_linear(128 / 255) * 4095)


def _rgb_gradient(n=128):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    return np.stack([x, y, 0.5 * (x + y)], 2)


@pytest.mark.parametrize("pattern", raw.PATTERNS)
def test_demosaic_smooth_gradient_is_good(pattern):
    g = _rgb_gradient()
    m = raw.bayer_mosaic(g, pattern, bits=16, linear=False)
    d = raw.demosaic_bilinear(m, pattern, bits=16)
    assert raw.psnr(d, g) > 40.0


@pytest.mark.parametrize("make", [raw.zone_plate, raw.siemens_star])
def test_demosaic_fine_detail_degrades(make):
    """Bilinear demosaic of a grey high-frequency target invents colour: the result has
    chroma where the source has none, and its PSNR falls far below the gradient's."""
    src = make(256)
    m = raw.bayer_mosaic(src, "RGGB", bits=16, linear=False)
    d = raw.demosaic_bilinear(m, "RGGB", bits=16)
    p = raw.psnr(d, src)
    smooth = raw.psnr(raw.demosaic_bilinear(raw.bayer_mosaic(_rgb_gradient(256), "RGGB", 16, False),
                                            "RGGB", 16), _rgb_gradient(256))
    assert p < smooth - 15.0, (p, smooth)
    chroma = np.abs(d - d.mean(axis=2, keepdims=True)).max(axis=2)
    assert chroma.max() > 0.2  # false colour on a grey target
    assert np.abs(src - src.mean(axis=2, keepdims=True)).max() < 1e-12


def test_psnr():
    a = np.zeros((4, 4), np.uint8)
    b = a.copy()
    assert raw.psnr(a, b) == float("inf")
    b[0, 0] = 255
    assert raw.psnr(a, b) == pytest.approx(10 * np.log10(16), rel=1e-9)


def test_pattern_names_match_opencv():
    cv2 = pytest.importorskip("cv2")
    img = np.zeros((8, 8, 3), np.uint8)
    img[..., 0] = 255
    codes = {"RGGB": cv2.COLOR_BayerBG2RGB, "BGGR": cv2.COLOR_BayerRG2RGB,
             "GRBG": cv2.COLOR_BayerGB2RGB, "GBRG": cv2.COLOR_BayerGR2RGB}
    for pat, code in codes.items():
        m = raw.bayer_mosaic(img, pat, bits=8, linear=False).astype(np.uint8)
        assert tuple(cv2.cvtColor(m, code)[4, 4]) == (255, 0, 0), pat
