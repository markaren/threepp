"""Fonts, 2D/3D text, billboard labels, and SVG -> meshes.

FontLoader.default_font() is embedded, so none of this needs a font asset.
"""
import threepp as tp


def test_text2d_is_a_mesh():
    font = tp.FontLoader().default_font()
    t = tp.Text2D(font, "Hi", size=1.0)
    assert isinstance(t, tp.Mesh)           # flat text is a renderable mesh
    assert t.geometry is not None
    t.set_text("Hello")                     # dynamic re-text
    t.set_color(0xff8800)
    t.position.set(1, 2, 0)                 # inherits the Object3D/Mesh API
    assert t.position.x == 1


def test_text_sprite_label():
    font = tp.FontLoader().default_font()
    s = tp.TextSprite(font)
    assert isinstance(s, tp.Sprite)         # a billboard that faces the camera
    s.set_text("robot-1")
    s.set_color(0x00ffcc)
    s.set_world_scale(0.5)
    s.set_horizontal_alignment(tp.HorizontalAlignment.Center)
    s.set_vertical_alignment(tp.VerticalAlignment.Above)
    assert s.get_text() == "robot-1"


def test_text_sprite_line_box():
    font = tp.FontLoader().default_font()
    strings = ["OTTER X", "Kayak 2", "gypq", "0.1 m"]   # capitals, a descender, descenders only, digits

    def sprite(text, box=None):
        s = tp.TextSprite(font, world_scale=20) if box is None else tp.TextSprite(font, world_scale=20, box=box)
        s.set_text(text)
        return s

    # the default sizes the sprite by its string's ink: 20 tall whatever the glyphs are, so
    # capitals alone are drawn larger than the same capitals beside a descender
    assert sprite("H").get_text_box() == tp.TextBox.Ink
    assert all(abs(sprite(t).scale.y - 20) < 1e-4 for t in strings)
    assert sprite("H").scale.x > 1.2 * sprite("Hg").scale.x * font.advance("H") / font.advance("Hg")

    # TextBox.Line: 20 is the height of a line of the font, so the glyphs are one size. The
    # sprite's width is its string's ink plus a fixed margin: I and II differ by one advance.
    line = {t: sprite(t, tp.TextBox.Line) for t in strings + ["I", "II"]}
    assert all(abs(s.scale.y - 20) < 1e-4 for s in line.values())
    advance = font.advance("I", 20 / (font.ascender() - font.descender()))
    assert abs(line["II"].scale.x - line["I"].scale.x - advance) < 0.4

    # switching an existing sprite re-rasterizes it; a line break adds a line
    s = sprite("H")
    wide = s.scale.x
    s.set_text_box(tp.TextBox.Line)
    assert s.get_text_box() == tp.TextBox.Line and s.scale.x < 0.9 * wide
    s.set_text("H\nH")
    assert s.scale.y > 30


def test_svg_parse_to_group():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
           '<path d="M0,0 L10,0 L5,10 Z" fill="#ff3300"/></svg>')
    group = tp.SVGLoader().parse(svg)
    assert isinstance(group, tp.Group)
    meshes = [0]
    group.traverse(lambda o: meshes.__setitem__(0, meshes[0] + (1 if isinstance(o, tp.Mesh) else 0)))
    assert meshes[0] >= 1                    # at least one filled shape became a mesh


def test_font_metrics_for_layout():
    font = tp.FontLoader().default_font()
    a, b = font.advance("a", 20), font.advance("b", 20)
    assert a > 0 and b > 0
    assert abs(font.advance("ab", 20) - (a + b)) < 1e-4     # advances add up, no kerning
    assert abs(font.advance("ab", 40) - 2 * (a + b)) < 1e-3  # and scale with size
    assert font.advance("ab" + chr(10) + "a", 20) == font.advance("ab", 20)  # widest line
    assert font.ascender(20) > 0 > font.descender(20)


def test_text_is_utf8():
    font = tp.FontLoader().default_font()
    micro = chr(0xB5) + "m"      # two characters, three UTF-8 bytes
    # it used to be measured (and drawn) as three '?' glyphs
    assert font.advance(micro, 20) != font.advance("??m", 20)
