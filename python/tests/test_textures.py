import numpy as np
import pytest

import threepp as tp


@pytest.mark.parametrize("pixels", [np.full((4, 4, 3), 0.5), np.ones((4, 4, 3), bool),
                                    np.full((4, 4, 3), 256), np.full((4, 4, 3), -1)],
                         ids=["float", "bool", "256", "-1"])
def test_pixels_that_are_not_bytes_raise(pixels):
    tex = tp.data_texture(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError, match="pixels must be"):
        tp.data_texture(pixels)
    with pytest.raises(ValueError, match="pixels must be"):
        tex.update_data(pixels)
    assert tex.to_numpy()[..., :3].max() == 0

    # Whole numbers from 0 to 255 are pixels, whatever their type and order.
    img = np.arange(4 * 4 * 4).reshape(4, 4, 4) * 4  # int64, up to 252
    assert np.array_equal(tp.data_texture(img).to_numpy(), img)
    assert np.array_equal(tp.data_texture(img.tolist()).to_numpy(), img)
    tex.update_data(np.asfortranarray(img))
    assert np.array_equal(tex.to_numpy(), img)


def test_texture_loader(checker_texture):
    tex = tp.TextureLoader().load(checker_texture, tp.ColorSpace.SRGB)
    assert tex is not None
    assert tex.color_space == tp.ColorSpace.SRGB


def test_textured_render_shows_both_checker_colours(renderer, lit_scene, checker_texture):
    tex = tp.TextureLoader().load(checker_texture, tp.ColorSpace.SRGB)
    mat = tp.MeshStandardMaterial()
    mat.map = tex
    lit_scene.add(tp.Mesh(tp.BoxGeometry(1.6, 1.6, 1.6), mat))

    cam = tp.PerspectiveCamera(55, 200 / 150, 0.1, 100)
    cam.position.set(2.2, 1.8, 3.0)
    cam.look_at(0, 0, 0)

    renderer.render(lit_scene, cam)
    img = renderer.read_pixels().astype(int)
    assert img.shape == (150, 200, 3)
    # White light keeps the hues apart, and the clear colour is neither: a lit box
    # without its map has no pixel on either side of these.
    red, blue = img[..., 0], img[..., 2]
    assert int((red > blue + 60).sum()) > 500, "no orange squares on the box"
    assert int((blue > red + 60).sum()) > 500, "no blue squares on the box"
