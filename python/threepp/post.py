"""Film post on the GPU: composite, grade, vignette, grain, fades and frame averaging, on NVIDIA Warp.

A film loop that grades its frames in NumPy works on one core, hundreds of milliseconds a frame at 1080p. Here the
frame is uploaded once, the passes run as kernels, and one 8-bit picture comes back for the encoder::

    from threepp.post import Post
    from threepp.lesson.media import Film

    fx = Post(renderer=renderer)
    with Film("shot.mp4", fx.width, fx.height, fps=24) as film:
        for i in range(frames):
            renderer.render(scene, camera)
            fx.load()                                    # that frame, as displayed
            fx.grade(gamma=1.07, contrast=0.4, shadows=(-0.07, 0, 0.1), highlights=(0.035, 0, -0.05))
            fx.vignette(0.22)
            fx.grain(0.01, seed=i)
            film.write(fx.read())

The picture is display values in 0..1. To composite in linear light: ``linearize()``, then ``shade`` and ``over``
with your layers (NumPy arrays, or Warp arrays your own kernels filled, which then never leave the GPU), then
``encode()``. ``depth(camera)`` is the rendered frame's depth for your kernels to test against. Every pass edits
``fx.image``, a ``wp.vec3`` array (height, width), so ``fx.apply(kernel, ...)`` runs a kernel of your own on it.

Needs ``pip install warp-lang``. Without a CUDA device it runs on the CPU, slowly.
"""

from __future__ import annotations

import numpy as np

try:
    import warp as wp
except ImportError as e:  # pragma: no cover - environment-dependent
    raise ImportError("threepp.post needs NVIDIA Warp: pip install warp-lang") from e

__all__ = ["Post"]


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #

@wp.func
def _to_linear(v: float) -> float:
    if v <= 0.04045:
        return v / 12.92
    return wp.pow((v + 0.055) / 1.055, 2.4)


@wp.func
def _to_srgb(v: float) -> float:
    v = wp.clamp(v, 0.0, 1.0)
    if v <= 0.0031308:
        return v * 12.92
    return 1.055 * wp.pow(v, 1.0 / 2.4) - 0.055


@wp.func
def _texel(src: wp.array(dtype=wp.uint8, ndim=3), i: int, j: int) -> wp.vec3:
    return wp.vec3(float(src[i, j, 0]), float(src[i, j, 1]), float(src[i, j, 2])) / 255.0


@wp.kernel
def _load(src: wp.array(dtype=wp.uint8, ndim=3), image: wp.array(dtype=wp.vec3, ndim=2)):
    i, j = wp.tid()
    image[i, j] = _texel(src, i, j)


@wp.kernel
def _accumulate(src: wp.array(dtype=wp.uint8, ndim=3), total: wp.array(dtype=wp.vec3, ndim=2)):
    i, j = wp.tid()
    total[i, j] = total[i, j] + _texel(src, i, j)


@wp.kernel
def _scaled(src: wp.array(dtype=wp.vec3, ndim=2), image: wp.array(dtype=wp.vec3, ndim=2), k: float):
    i, j = wp.tid()
    image[i, j] = src[i, j] * k


@wp.kernel
def _linearize(image: wp.array(dtype=wp.vec3, ndim=2)):
    i, j = wp.tid()
    c = image[i, j]
    image[i, j] = wp.vec3(_to_linear(c[0]), _to_linear(c[1]), _to_linear(c[2]))


@wp.kernel
def _encode(image: wp.array(dtype=wp.vec3, ndim=2)):
    i, j = wp.tid()
    c = image[i, j]
    image[i, j] = wp.vec3(_to_srgb(c[0]), _to_srgb(c[1]), _to_srgb(c[2]))


@wp.kernel
def _shade(image: wp.array(dtype=wp.vec3, ndim=2), mask: wp.array(dtype=float, ndim=2), tint: wp.vec3):
    i, j = wp.tid()
    image[i, j] = wp.cw_mul(image[i, j], tint + (wp.vec3(1.0, 1.0, 1.0) - tint) * mask[i, j])


@wp.kernel
def _over(image: wp.array(dtype=wp.vec3, ndim=2), layer: wp.array(dtype=wp.vec4, ndim=2), premultiplied: int,
          shoulder: float, opacity: float):
    i, j = wp.tid()
    texel = layer[i, j]
    alpha = texel[3]
    colour = wp.vec3(texel[0], texel[1], texel[2])
    if shoulder > 0.0:
        # the roll-off is of the layer's own colour, so take the alpha out of it first
        if premultiplied != 0:
            colour = colour / wp.max(alpha, 1.0e-4)
        colour = wp.vec3(1.0 - wp.exp(-shoulder * colour[0]), 1.0 - wp.exp(-shoulder * colour[1]),
                         1.0 - wp.exp(-shoulder * colour[2])) * alpha
    elif premultiplied == 0:
        colour = colour * alpha
    # `colour` is premultiplied here: a layer with no alpha adds its light (a glow, say)
    image[i, j] = image[i, j] * (1.0 - alpha * opacity) + colour * opacity


@wp.kernel
def _grade(image: wp.array(dtype=wp.vec3, ndim=2), exposure: float, gamma: float, contrast: float,
           saturation: float, shadows: wp.vec3, highlights: wp.vec3):
    i, j = wp.tid()
    c = image[i, j] * exposure
    c = wp.vec3(wp.pow(wp.max(c[0], 0.0), gamma), wp.pow(wp.max(c[1], 0.0), gamma), wp.pow(wp.max(c[2], 0.0), gamma))
    curve = wp.cw_mul(wp.cw_mul(c, c), wp.vec3(3.0, 3.0, 3.0) - c * 2.0)
    c = c * (1.0 - contrast) + curve * contrast
    luma = wp.dot(c, wp.vec3(0.30, 0.59, 0.11))
    grey = wp.vec3(luma, luma, luma)
    c = grey + (c - grey) * saturation
    dark = wp.clamp(1.0 - luma * 1.6, 0.0, 1.0)
    bright = wp.clamp(luma * 1.8 - 0.8, 0.0, 1.0)
    image[i, j] = wp.cw_mul(c, wp.vec3(1.0, 1.0, 1.0) + shadows * dark + highlights * bright)


@wp.kernel
def _vignette(image: wp.array(dtype=wp.vec3, ndim=2), strength: float, size_x: float, size_y: float, power: float):
    i, j = wp.tid()
    x = (float(j) / float(image.shape[1]) - 0.5) / size_x
    y = (float(i) / float(image.shape[0]) - 0.5) / size_y
    r2 = wp.clamp(x * x + y * y, 0.0, 1.2)
    image[i, j] = image[i, j] * (1.0 - strength * wp.pow(r2, power))


@wp.kernel
def _grain(image: wp.array(dtype=wp.vec3, ndim=2), amount: float, seed: int):
    i, j = wp.tid()
    state = wp.rand_init(seed, i * image.shape[1] + j)
    n = amount * wp.randn(state)
    image[i, j] = image[i, j] + wp.vec3(n, n, n)


@wp.kernel
def _fade(image: wp.array(dtype=wp.vec3, ndim=2), amount: float, colour: wp.vec3):
    i, j = wp.tid()
    image[i, j] = image[i, j] + (colour - image[i, j]) * amount


@wp.kernel
def _store(image: wp.array(dtype=wp.vec3, ndim=2), out: wp.array(dtype=wp.uint8, ndim=3)):
    i, j = wp.tid()
    c = image[i, j]
    for k in range(3):
        out[i, j, k] = wp.uint8(wp.clamp(c[k] * 255.0 + 0.5, 0.0, 255.0))


@wp.kernel
def _planar_depth(raw: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2), near: float, far: float,
                  orthographic: int):
    # VulkanRenderer::decodeDepthAOV: the buffer is reverse-Z, 1 at the near plane and 0 at the far one
    i, j = wp.tid()
    z = raw[i, j]
    if orthographic != 0:
        out[i, j] = far - z * (far - near)
    elif z <= 0.0:
        out[i, j] = far
    else:
        out[i, j] = (near * far) / (near + z * (far - near))


# --------------------------------------------------------------------------- #
# The pass chain
# --------------------------------------------------------------------------- #

class Post:
    """A picture on the GPU and the passes a film makes over it. Every pass returns the Post, so they chain.

    Parameters
    ----------
    width, height : int
        The picture's size. Left out, the renderer's.
    renderer : threepp.VulkanRenderer or threepp.GLRenderer, optional
        Where ``load()`` and ``add()`` take the frame from when given none (its ``read_pixels()``), and ``depth()``
        the depth (Vulkan only).
    device : str, optional
        A Warp device. Default: Warp's own, which is the first CUDA device where there is one.
    """

    def __init__(self, width=None, height=None, *, renderer=None, device=None):
        if width is None or height is None:
            if renderer is None:
                raise ValueError("Post: give width and height, or a renderer")
            width, height = renderer.size()
        wp.init()
        self.device = wp.get_device(device)
        self.width, self.height = int(width), int(height)
        shape = (self.height, self.width)
        self.image = wp.zeros(shape, dtype=wp.vec3, device=self.device)
        self._in = wp.zeros(shape + (3,), dtype=wp.uint8, device=self.device)
        self._out = wp.zeros(shape + (3,), dtype=wp.uint8, device=self.device)
        self._back = wp.zeros(shape + (3,), dtype=wp.uint8, device="cpu", pinned=self.device.is_cuda)
        self._sum = None
        self._count = 0
        self._depth = None
        self._renderer = renderer

    def _run(self, kernel, inputs, dim=None):
        wp.launch(kernel, dim=dim or (self.height, self.width), inputs=inputs, device=self.device)

    def _frame(self, rgb):
        """`rgb`, or the renderer's last frame, as an (H, W, 3 or 4) uint8 array on this device."""
        if rgb is None:
            if self._renderer is None:
                raise ValueError("Post: no renderer was given, so pass the frame")
            rgb = self._renderer.read_pixels()
        gpu = isinstance(rgb, wp.array)
        a = rgb if gpu else np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype != (wp.uint8 if gpu else np.uint8):
            raise ValueError(f"Post: expected an (H, W, 3) or (H, W, 4) uint8 frame, got {a.shape} {a.dtype}")
        if tuple(a.shape[:2]) != (self.height, self.width):
            raise ValueError(f"Post: the frame is {a.shape[1]}x{a.shape[0]}, the picture {self.width}x{self.height}")
        if gpu:
            if a.device != self.device:
                raise ValueError(f"Post: the frame is on {a.device}, this picture on {self.device}")
            return a
        wp.copy(self._in, wp.from_numpy(np.ascontiguousarray(a[..., :3]), dtype=wp.uint8, device="cpu"))
        return self._in

    def _layer(self, value, dtype):
        """A (H, W) device array of `dtype` from a Warp array or NumPy (vec4 also takes (H, W, 4) floats)."""
        shape = (self.height, self.width)
        if isinstance(value, wp.array):
            if value.device != self.device:
                raise ValueError(f"Post: the layer is on {value.device}, this picture on {self.device}")
            if dtype is wp.vec4 and value.ndim == 3 and value.shape[2] == 4 and value.dtype == wp.float32:
                value = value.view(wp.vec4)
            element = wp.float32 if dtype is float else dtype
            if value.dtype != element or tuple(value.shape) != shape:
                raise ValueError(f"Post: expected a {shape} array of {element.__name__}, got {value.shape} {value.dtype}")
            return value
        a = np.ascontiguousarray(value, np.float32)
        want = shape + (4,) if dtype is wp.vec4 else shape
        if a.shape != want:
            raise ValueError(f"Post: expected an array of shape {want}, got {a.shape}")
        return wp.array(a, dtype=dtype, device=self.device)

    # -- in and out ------------------------------------------------------------

    def load(self, rgb=None):
        """Make a frame the picture: `rgb`, an (H, W, 3|4) uint8 array (NumPy or Warp; alpha is ignored), or without
        it the renderer's last frame."""
        self._run(_load, [self._frame(rgb), self.image])
        wp.synchronize_device(self.device)  # a Warp `rgb` may be a view its owner is about to overwrite
        return self

    def read(self):
        """The picture as a new (H, W, 3) uint8 array, for ``Film.write``."""
        self._run(_store, [self.image, self._out])
        wp.copy(self._back, self._out)
        wp.synchronize_device(self.device)
        return self._back.numpy().copy()

    def add(self, rgb=None):
        """Add a frame (as ``load`` takes it) to the average that ``average()`` makes: motion blur from sub-frames."""
        src = self._frame(rgb)
        if self._sum is None:
            self._sum = wp.zeros((self.height, self.width), dtype=wp.vec3, device=self.device)
        if self._count == 0:
            self._sum.zero_()
        self._run(_accumulate, [src, self._sum])
        wp.synchronize_device(self.device)
        self._count += 1
        return self

    def average(self):
        """Make the mean of the frames added since the last call the picture."""
        if self._count == 0:
            raise ValueError("Post.average: nothing was added")
        self._run(_scaled, [self._sum, self.image, 1.0 / self._count])
        self._count = 0
        return self

    def depth(self, camera):
        """The depth of the renderer's last frame as a Warp array on this device, without a second render. It is what
        ``read_depth`` gives: each pixel's distance along the camera's axis in scene units, the far plane where there
        is nothing, at the size the renderer rendered. Needs a VulkanRenderer. The next call writes into the same
        array."""
        read_raw = getattr(self._renderer, "read_gbuffer_aov_raw", None)
        if read_raw is None:
            raise ValueError("Post.depth: needs a VulkanRenderer")
        raw = read_raw("depth")
        if raw is None:
            raise RuntimeError("Post.depth: nothing rendered yet")
        z = wp.array(raw.view(np.float32)[..., 0], dtype=float, device=self.device)
        if self._depth is None or self._depth.shape != z.shape:
            self._depth = wp.zeros(z.shape, dtype=float, device=self.device)
        orthographic = int(camera.projection_matrix.elements()[11] == 0.0)
        self._run(_planar_depth, [z, self._depth, float(camera.near), float(camera.far), orthographic], dim=z.shape)
        return self._depth

    # -- passes ----------------------------------------------------------------

    def linearize(self):
        """Display (sRGB) values to linear light, to composite in."""
        self._run(_linearize, [self.image])
        return self

    def encode(self):
        """Linear light back to display (sRGB) values, clamped to 0..1."""
        self._run(_encode, [self.image])
        return self

    def shade(self, mask, tint=(0.0, 0.0, 0.0)):
        """A shadow: `mask` ((H, W) float) 1 leaves the picture as it is, 0 multiplies it by `tint`."""
        self._run(_shade, [self.image, self._layer(mask, float), wp.vec3(*tint)])
        return self

    def over(self, layer, *, premultiplied=True, shoulder=0.0, opacity=1.0):
        """Composite an RGBA layer ((H, W, 4) float, or wp.vec4) over the picture. `premultiplied`: its colour is
        already times its alpha. `shoulder` > 0 rolls the layer's colour off as 1 - exp(-shoulder * colour), so that
        bright parts keep their shape."""
        self._run(_over, [self.image, self._layer(layer, wp.vec4), int(premultiplied), float(shoulder), float(opacity)])
        return self

    def grade(self, *, exposure=1.0, gamma=1.0, contrast=0.0, saturation=1.0, shadows=(0.0, 0.0, 0.0),
              highlights=(0.0, 0.0, 0.0)):
        """In order: times `exposure`; each channel to the power `gamma`; `contrast` (0..1) of the way to an S curve;
        `saturation` about the luma; then gains of 1 + `shadows` in the dark and 1 + `highlights` in the bright (a
        split tone). Every default leaves the picture as it is."""
        self._run(_grade, [self.image, float(exposure), float(gamma), float(contrast), float(saturation),
                           wp.vec3(*shadows), wp.vec3(*highlights)])
        return self

    def vignette(self, strength=0.2, *, size=(0.62, 0.75), power=1.3):
        """Darken towards the corners by about `strength`, over an ellipse of `size` (in picture widths and
        heights)."""
        self._run(_vignette, [self.image, float(strength), float(size[0]), float(size[1]), float(power)])
        return self

    def grain(self, amount, seed):
        """Add film grain of standard deviation `amount` (of 0..1). The same `seed` gives the same grain, so pass the
        frame number."""
        self._run(_grain, [self.image, float(amount), int(seed)])
        return self

    def fade(self, amount, to=(0.0, 0.0, 0.0)):
        """Move `amount` (0..1) of the way to the colour `to`: 0 leaves the picture, 1 is the colour alone."""
        self._run(_fade, [self.image, float(amount), wp.vec3(*to)])
        return self

    def apply(self, kernel, *inputs):
        """Run your own ``@wp.kernel`` over the picture: its first parameter is the image (wp.vec3, ndim 2), the rest
        are `inputs`; it is launched once per pixel, ``wp.tid()`` giving (row, column)."""
        self._run(kernel, [self.image, *inputs])
        return self
