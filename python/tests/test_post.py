"""threepp.post: the film passes against the same arithmetic in NumPy, on Warp's CPU device.

Needs Warp (pip install warp-lang), no GPU and no renderer. Skips cleanly without it.
"""
import numpy as np
import pytest
import threepp as tp

wp = pytest.importorskip("warp")

from threepp.post import Post   # noqa: E402

H, W = 24, 40


def make(width=W, height=H):
    return Post(width, height, device="cpu")


def noise_frame(seed=0, channels=3):
    return np.random.default_rng(seed).integers(0, 256, (H, W, channels), np.uint8)


def rgba_layer(seed):
    return np.random.default_rng(seed).random((H, W, 4), np.float32)


def to_u8(x):
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def assert_same_picture(got, want):
    """Equal but for the last bit of the float arithmetic landing on the other side of a rounding."""
    d = np.abs(got.astype(int) - want.astype(int))
    assert d.max() <= 1 and (d != 0).mean() < 0.01, (d.max(), (d != 0).mean())


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1.0 / 2.4) - 0.055)


def test_load_and_read_give_back_every_byte():
    every = np.arange(H * W * 3).reshape(H, W, 3).astype(np.uint8)   # all 256 values, many times
    fx = make()
    assert np.array_equal(fx.load(every).read(), every)
    assert np.array_equal(fx.load(every).linearize().encode().read(), every)
    rgba = noise_frame(channels=4)
    assert np.array_equal(fx.load(rgba).read(), rgba[..., :3])
    on_device = wp.array(every, dtype=wp.uint8, device="cpu")
    assert np.array_equal(fx.load(on_device).read(), every)


def test_a_read_frame_stays_as_it_was():
    fx = make()
    first = fx.load(noise_frame(1)).read()
    fx.load(noise_frame(2)).read()
    assert np.array_equal(first, noise_frame(1))


def test_grade_and_vignette_match_numpy():
    frame = noise_frame()
    c = frame.astype(np.float32) / 255.0
    c = (c * 1.1) ** 1.07
    c = c * 0.62 + c * c * (3.0 - 2.0 * c) * 0.38
    luma = c @ np.array([0.30, 0.59, 0.11], np.float32)
    c = luma[..., None] + (c - luma[..., None]) * 0.8
    c = c * (1.0 + np.clip(1.0 - luma * 1.6, 0, 1)[..., None] * np.array([-0.07, 0.0, 0.10], np.float32)
             + np.clip(luma * 1.8 - 0.8, 0, 1)[..., None] * np.array([0.035, 0.0, -0.05], np.float32))
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = np.clip(((x / W - 0.5) / 0.62) ** 2 + ((y / H - 0.5) / 0.75) ** 2, 0, 1.2)
    want = to_u8(c * (1.0 - 0.22 * r2 ** 1.3)[..., None])

    got = (make().load(frame)
           .grade(exposure=1.1, gamma=1.07, contrast=0.38, saturation=0.8,
                  shadows=(-0.07, 0.0, 0.10), highlights=(0.035, 0.0, -0.05))
           .vignette(0.22, size=(0.62, 0.75), power=1.3)
           .read())
    assert_same_picture(got, want)


def test_every_grade_default_leaves_the_picture():
    frame = noise_frame()
    assert np.array_equal(make().load(frame).grade().read(), frame)


def test_composite_in_linear_light_matches_numpy():
    frame = noise_frame()
    shadow = np.random.default_rng(3).random((H, W), np.float32)
    layers = [rgba_layer(4), rgba_layer(5)]
    tint = np.array([0.50, 0.60, 0.80], np.float32)
    lin = srgb_to_linear(frame.astype(np.float32) / 255.0) * (tint + (1.0 - tint) * shadow[..., None])
    for layer in layers:
        a = layer[..., 3:4]
        colour = 1.0 - np.exp(-1.5 * layer[..., :3] / np.maximum(a, 1e-4))
        lin = lin * (1.0 - a) + colour * a
    want = to_u8(linear_to_srgb(lin))

    fx = make().load(frame).linearize().shade(shadow, tint)
    fx.over(layers[0], shoulder=1.5)                                          # NumPy
    fx.over(wp.array(layers[1], dtype=wp.vec4, device="cpu"), shoulder=1.5)   # already on the device
    assert_same_picture(fx.encode().read(), want)


@pytest.mark.parametrize("premultiplied", [True, False])
def test_over(premultiplied):
    frame = noise_frame()
    layer = rgba_layer(6)
    a = layer[..., 3:4]
    colour = layer[..., :3]
    base = frame.astype(np.float32) / 255.0
    want = base * (1.0 - a * 0.7) + (colour if premultiplied else colour * a) * 0.7
    as_floats = wp.array(layer, dtype=float, device="cpu")                    # (H, W, 4) floats do too
    got = make().load(frame).over(as_floats, premultiplied=premultiplied, opacity=0.7).read()
    assert_same_picture(got, to_u8(want))


def test_a_premultiplied_layer_without_alpha_adds_its_light():
    layer = np.zeros((H, W, 4), np.float32)
    layer[..., 0] = 0.25
    got = make().load(np.full((H, W, 3), 100, np.uint8)).over(layer).read()
    assert (got[..., 0] == 164).all() and (got[..., 1:] == 100).all()


def test_fade():
    frame = noise_frame()
    white = (236 / 255, 240 / 255, 246 / 255)
    assert np.array_equal(make().load(frame).fade(0.0, white).read(), frame)
    assert (make().load(frame).fade(1.0, white).read() == (236, 240, 246)).all()
    assert (make().load(frame).fade(1.0).read() == 0).all()
    half = make().load(frame).fade(0.5).read()
    assert_same_picture(half, to_u8(frame.astype(np.float32) / 255.0 * 0.5))


def test_grain_is_the_same_for_the_same_seed():
    grey = np.full((200, 300, 3), 128, np.uint8)
    fx = make(300, 200)
    a = fx.load(grey).grain(0.02, seed=7).read()
    b = fx.load(grey).grain(0.02, seed=7).read()
    c = fx.load(grey).grain(0.02, seed=8).read()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])   # no colour speckle
    noise = a[..., 0].astype(float) - 128.0
    assert abs(noise.mean()) < 0.2
    assert noise.std() == pytest.approx(0.02 * 255, rel=0.05)
    assert np.array_equal(fx.load(grey).grain(0.0, seed=7).read(), grey)


def test_average_of_sub_frames():
    frames = [noise_frame(s) for s in range(3)]
    fx = make()
    for f in frames:
        fx.add(f)
    assert_same_picture(fx.average().read(), (np.mean(frames, axis=0) + 0.5).astype(np.uint8))
    fx.add(frames[0]).add(frames[0])                     # the next average starts from nothing
    assert np.array_equal(fx.average().read(), frames[0])
    with pytest.raises(ValueError):
        fx.average()


@wp.kernel
def _invert(image: wp.array(dtype=wp.vec3, ndim=2), amount: float):
    i, j = wp.tid()
    image[i, j] = image[i, j] + (wp.vec3(1.0, 1.0, 1.0) - image[i, j] * 2.0) * amount


def test_apply_runs_your_own_kernel():
    frame = noise_frame()
    assert np.array_equal(make().load(frame).apply(_invert, 1.0).read(), 255 - frame)


def test_wrong_inputs_say_so():
    fx = make()
    with pytest.raises(ValueError, match="no renderer"):
        fx.load()
    with pytest.raises(ValueError):
        fx.load(np.zeros((H, W + 1, 3), np.uint8))
    with pytest.raises(ValueError):
        fx.load(np.zeros((H, W), np.uint8))
    with pytest.raises(ValueError):
        fx.load(np.zeros((H, W, 3), np.float32))                  # 0..1 floats would load as black
    with pytest.raises(ValueError):
        fx.over(np.zeros((H, W, 3), np.float32))
    with pytest.raises(ValueError):
        fx.shade(wp.zeros((H, W + 1), dtype=float, device="cpu"))
    with pytest.raises(ValueError):
        Post(device="cpu")


class _StubRenderer:
    """What Post asks of a VulkanRenderer: the size, the last frame and its depth buffer."""

    def __init__(self, rgb, depth):
        self.rgb, self.depth = rgb, np.ascontiguousarray(depth, np.float32)

    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]

    def read_pixels(self):
        return self.rgb.copy()

    def read_gbuffer_aov_raw(self, aov):
        assert aov == "depth"
        return self.depth.view(np.uint8).reshape(self.depth.shape + (4,)).copy()


def test_takes_the_frame_and_its_depth_from_a_renderer():
    z = np.random.default_rng(9).random((H, W), np.float32)   # the buffer is reverse-Z: 1 near, 0 far
    z[0] = 0.0
    r = _StubRenderer(noise_frame(), z)
    fx = Post(renderer=r, device="cpu")
    assert (fx.width, fx.height) == (W, H)
    assert np.array_equal(fx.load().read(), r.rgb)
    assert np.array_equal(fx.add().average().read(), r.rgb)

    near, far = 0.5, 200.0
    camera = tp.PerspectiveCamera(50, W / H, near, far)
    got = fx.depth(camera).numpy()
    assert np.allclose(got, np.where(z > 0, near * far / (near + z * (far - near)), far), rtol=1e-5)
    assert (got[0] == far).all()                              # background

    camera = tp.OrthographicCamera(-2, 2, 1, -1, near, far)
    assert np.allclose(fx.depth(camera).numpy(), far - z * (far - near), rtol=1e-5)

    with pytest.raises(ValueError, match="VulkanRenderer"):
        make().depth(camera)
