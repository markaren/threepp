"""threepp.lesson, the experimental explainer-video toolkit: its clocks, the
measured-speech layout, the code tokenizer, the HUD's wrapping and its pool, the file
writers and Film, every mode of the shared command line but the film itself, and one
headless frame through Stage and Hud on the session renderer.
"""
import json
import struct
import sys
import zlib

import numpy as np
import pytest

import threepp as tp
from threepp import lesson


def test_timing_and_speech(tmp_path):
    tl = lesson.Timeline().add("a", 0.0, 2.0).then("b", 3.0, gap=1.0)
    assert tl.span("b") == (3.0, 6.0) and tl.duration == 6.0
    assert tl.p("a", 1.0) == pytest.approx(0.5) and tl.which(4.0) == "b"
    tl.then("c", 1.0, gap=2.0)                                        # a 0..2, b 3..6, c 8..9
    assert [tl.which(t) for t in (-1.0, 2.5, 7.0, 8.0, 99.0)] == ["a", "a", "b", "c", "c"]

    k = lesson.Keys([(0.0, [0, 0, 0]), (2.0, [2, 4, 6])])
    assert np.allclose(k(1.0), [1, 2, 3]) and np.allclose(k(-1.0), [0, 0, 0]) and np.allclose(k(9.0), [2, 4, 6])

    # the film clock: a hold stops the script clock for d seconds of film
    tm = lesson.TimeMap([(2.0, 1.5, "x"), (5.0, 0.5, "y")])
    assert tm.film(1.0) == 1.0 and tm.film(3.0) == 4.5 and tm.film(6.0) == 8.0
    assert tm.script(2.75) == (2.0, ("x", 0.5))
    for t in (0.3, 1.9, 2.5, 4.9, 5.4, 7.0):
        assert tm.script(tm.film(t)) == (pytest.approx(t), None)

    # captions laid out from measured speech: [lead-in, a, gap, b, tail], then [c, tail]
    cache = tmp_path / "demo.speech.json"
    cache.write_text(json.dumps({"af_heart": {"a": {"s": 2.0, "said": "Alpha."}, "b": {"s": 1.0, "said": "Beta."},
                                              "c": {"s": 3.0, "said": "three p p runs at 60 frames per second."}}}))
    sp = lesson.Speech({"a": "Alpha.", "b": "Beta.", "c": "threepp runs at {n} fps.", "d": "four words, not measured"},
                       str(cache), voice_only={"b"})
    tl, cap = sp.layout([("one", 0.5, ["a", "b"], 1.0), ("two", 0.0, ["c"], 0.5)], gap=0.2, slack=0.9)
    assert cap["a"] == pytest.approx((0.5, 3.4)) and cap["b"] == pytest.approx((3.6, 5.5))
    assert cap["c"] == pytest.approx((6.5, 10.4))
    assert tl.span("one") == pytest.approx((0.0, 6.5)) and tl.span("two") == pytest.approx((6.5, 10.9))
    assert sp.seconds("d") == pytest.approx(0.42 * 4 + 0.4)          # unmeasured: estimated from its words
    caps = sp.captions(cap, fields={"n": 60})
    assert caps[1][3] is False and len(caps[0]) == 3                  # b is spoken, not drawn
    assert caps[2][2] == "threepp runs at 60 fps." and sp.stale() == []
    assert lesson.spoken("threepp runs at 60 fps.") == "three p p runs at 60 frames per second."
    with pytest.raises(TypeError):
        lesson.DEFAULT_WORDS["x"] = "y"                               # read-only: a lesson passes words=

    # a line longer than its caption: needs 5 s, gets 3.4 s plus a 0.5 s hold inside it
    extra = lesson.overruns([(0.0, 4.0), (10.0, 20.0)], [5.0, 1.0], holds=[(2.0, 0.5)])
    assert len(extra) == 1 and extra[0][:2] == (0, pytest.approx(4.0 - lesson.VOICE_TAIL))
    assert extra[0][2] == pytest.approx(5.0 - (4.0 - lesson.VOICE_TAIL - lesson.VOICE_LEAD + 0.5))


def test_every_line_ends_within_its_caption():
    """The film's holds give each line the time it needs, in a caption too short to be read as well."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        t, caps = 0.0, []
        for length in rng.uniform(0.1, 6.0, 5):
            caps.append((t, t + length))
            t += length + rng.uniform(0.0, 1.0)
        need = rng.uniform(0.3, 8.0, 5)
        tm = lesson.TimeMap()
        for _, at, d in lesson.overruns(caps, need):
            tm.add(at, d, ("voice", None))
        for (a, b), s in zip(caps, need):
            assert tm.film(a) + lesson.VOICE_LEAD + s <= tm.film(b) + 1e-9
    assert lesson.overruns([(0.0, 0.2)], [0.0]) == []                  # nothing to say takes no time


def test_spoken_units():
    say = lesson.spoken
    assert say("5 m/s, 20 mm/s and 9.81 m/s²") == ("5 metres per second, 20 millimetres per second and "
                                                   "9.81 metres per second squared")
    assert say("1 s, 1 m/s, 11 s, 0.1 m, 1%") == "1 second, 1 metre per second, 11 seconds, 0.1 metres, 1 percent"
    assert say("in the 1990s and the '60s, for 30s") == "in the 1990s and the '60s, for 30 seconds"


def test_narration_cache(tmp_path, monkeypatch):
    """A clip and its word times take their names together, when both are whole; a caption without a word is a clip of no
    length."""
    from types import SimpleNamespace as Obj
    from threepp.lesson import speech

    def pipeline(**_):
        token = Obj(text="Alpha.", start_ts=0.1, end_ts=0.4)
        return lambda say, voice, speed: [Obj(audio=np.full(12000, 0.2, np.float32), tokens=[token])] if say else []
    monkeypatch.setitem(sys.modules, "kokoro", Obj(KPipeline=pipeline))
    narr = lesson.Narration(cache_dir=str(tmp_path))

    def interrupted(path, samples, rate):
        open(path, "wb").write(b"RIFF")
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(speech, "write_wav", interrupted)
        with pytest.raises(KeyboardInterrupt):
            narr.clip("Alpha.")
    assert len(narr.clip("Alpha.")) == 12000 and narr.word_times("Alpha.") == [("Alpha", 0.1, 0.4)]
    assert len(narr.clip("")) == 0 and len(narr.clip("...")) == 0 and narr.word_times("...") == []
    assert not list(tmp_path.glob("*.part.*"))


def test_speech_stretch(tmp_path):
    cache = tmp_path / "s.speech.json"
    cache.write_text(json.dumps({"af_heart": {"a": {"s": 3.0, "said": "Alpha."}, "b": {"s": 0.5, "said": "Beta."}}}))
    sp = lesson.Speech({"a": "Alpha.", "b": "Beta."}, str(cache))
    tm = sp.stretch({"a": (0.0, 2.0), "b": (2.0, 4.0)}, margin=0.3)
    # a needs 3.3 s of a 2 s caption: the film holds the shortfall where a's speech should end; b fits
    (t, d, tag), = tm.holds
    assert tag == ("speech", "a") and t == pytest.approx(2.0 - lesson.VOICE_TAIL)
    assert d == pytest.approx(3.3 - (2.0 - lesson.VOICE_LEAD - lesson.VOICE_TAIL))
    assert tm.film(1.0) == 1.0 and tm.film(2.0) == pytest.approx(2.0 + d)


def test_tokenize():
    col = lesson.CODE_COLOURS
    assert lesson.tokenize("#include <threepp/threepp.hpp>", "cpp") == [
        (0, "#include", col["pre"]), (9, "<threepp/threepp.hpp>", col["str"])]
    kinds = {s: c for _, s, c in lesson.tokenize("auto m = tp::Mesh(0x20, 1.5f); // a mesh", "cpp")}
    assert kinds["auto"] == col["kw"] and kinds["tp"] == col["mod"] and kinds["Mesh"] == col["type"]
    assert kinds["0x20"] == col["num"] and kinds["1.5f"] == col["num"] and kinds["// a mesh"] == col["com"]
    assert kinds["m"] == col["id"] and kinds["("] == col["punc"] and " " not in kinds
    kinds = {s: c for _, s, c in lesson.tokenize('x = foo("hi")  # go', "py")}
    assert kinds["foo"] == col["fn"] and kinds['"hi"'] == col["str"] and kinds["# go"] == col["com"]
    assert {s: c for _, s, c in lesson.tokenize("void f()", "cpp")}["void"] == col["id"]
    assert {s: c for _, s, c in lesson.tokenize("void f()", "cpp", lesson.KEYWORDS["cpp"] | {"void"})}["void"] == col["kw"]
    with pytest.raises(TypeError):
        lesson.CODE_COLOURS["kw"] = 0                                  # read-only: tokenize(palette=)


def test_hud_wrap_and_pool():
    ov = lesson.Hud(400, 300, pool_limit=8)
    text = "the quick brown fox jumps over the lazy dog"
    lines = ov.wrap(text, 20, 140)
    assert len(lines) > 1 and " ".join(lines) == text and all(ov.text_width(l, 20) <= 140 for l in lines)
    balanced = ov.wrap_balanced(text, 20, 140)
    assert len(balanced) == len(lines) and " ".join(balanced) == text
    assert max(ov.text_width(l, 20) for l in balanced) <= 141          # never wider than asked (lo < hi)
    # a string that changes every frame: the pool releases old ones at end(), never this frame's
    for f in range(30):
        ov.begin()
        ov.text(10, 10, f"{f:03d}", size=20)
        ov.end()
        assert ov._pool[("text", f"{f:03d}", 20, "regular")][0].visible
        assert sum(len(v) for v in ov._pool.values()) <= 8 and len(ov.scene.children) <= 8
    # live text draws per glyph: the ten digits serve every number, and lay out as the string does
    live = lesson.Hud(400, 300)
    for f in range(100):
        live.begin()
        live.text(10, 10, f"{f:04d}", size=20, live=True)
        live.end()
    assert len(live._pool) <= 10
    assert live.text_width("0123", 20) == pytest.approx(sum(live.text_width(c, 20) for c in "0123"), abs=1e-3)


def test_film(tmp_path, monkeypatch):
    from threepp.lesson import media
    monkeypatch.setattr(media, "ffmpeg_exe", lambda prefer="bundled": None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        lesson.Film(str(tmp_path / "none.mp4"), 32, 32)
    monkeypatch.undo()
    if media.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg (imageio-ffmpeg or PATH)")
    frame = np.zeros((48, 64, 3), np.uint8)
    out = tmp_path / "a.mp4"
    with lesson.Film(str(out), 64, 48, fps=10, preset="ultrafast") as film:
        for k in range(5):
            frame[:, :, 0] = 50 * k
            film.write(frame)
    assert out.stat().st_size > 0 and not (tmp_path / "a.mp4.part.mp4").exists()
    with pytest.raises(ZeroDivisionError):
        with lesson.Film(str(tmp_path / "b.mp4"), 64, 48, fps=10, preset="ultrafast") as film:
            film.write(frame)
            1 / 0
    assert not (tmp_path / "b.mp4").exists() and not (tmp_path / "b.mp4.part.mp4").exists()


def _decoded(path, *args):
    import subprocess
    from threepp.lesson import media
    return subprocess.run([media.ffmpeg_exe(), "-loglevel", "error", "-i", str(path), *args, "-"],
                          capture_output=True, check=True).stdout


def test_film_is_as_long_as_its_frames(tmp_path):
    from threepp.lesson import media
    if media.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg (imageio-ffmpeg or PATH)")
    wav, rate, w, h = tmp_path / "tone.wav", 16000, 320, 180
    noise = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    for seconds in (0.5, 9.0):                                          # shorter and longer than the 4 s of picture
        media.write_wav(str(wav), 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate), rate)
        out = tmp_path / f"{seconds}.mp4"
        with lesson.Film(out, w, h, fps=25, preset="ultrafast", audio=wav) as film:      # (paths, not strings)
            for k in range(100):
                film.write(np.roll(noise, k, axis=1))
        assert film.path == str(out)
        assert len(_decoded(out, "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "gray")) == 100 * w * h
        sound = len(_decoded(out, "-map", "0:a", "-f", "s16le", "-ac", "1", "-ar", str(rate))) / 2 / rate
        assert sound == pytest.approx(min(seconds, 4.0), abs=0.1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0.5.mp4", "9.0.mp4", "tone.wav"]


def test_film_takes_its_own_frames_only(tmp_path):
    from threepp.lesson import media
    if media.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg (imageio-ffmpeg or PATH)")
    with pytest.raises(ValueError, match="65x49"):
        lesson.Film(tmp_path / "odd.mp4", 65, 49)
    for frame, why in ((np.zeros((48, 80, 3), np.uint8), "80x48.*64x48"), (np.zeros((48, 64, 4), np.uint8), r"\(48, 64, 4\)"),
                       (np.full((48, 64, 3), 0.5), "uint8")):
        with pytest.raises(ValueError, match=why):
            with lesson.Film(tmp_path / "a.mp4", 64, 48) as film:
                film.write(frame)
    assert list(tmp_path.iterdir()) == []


def test_film_colours(tmp_path):
    """The file says BT.709, so its picture is converted with that matrix, by any ffmpeg."""
    from threepp.lesson import media
    if media.ffmpeg_exe() is None:
        pytest.skip("no ffmpeg (imageio-ffmpeg or PATH)")
    with lesson.Film(tmp_path / "green.mp4", 64, 48, fps=10, crf=1, preset="ultrafast") as film:
        for _ in range(2):
            film.write(np.full((48, 64, 3), (0, 255, 0), np.uint8))
    y, u, v = (p[len(p) // 2] for p in np.split(np.frombuffer(
        _decoded(tmp_path / "green.mp4", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv444p"), np.uint8), 3))
    assert (y, u, v) == (pytest.approx(173, abs=1), pytest.approx(42, abs=1), pytest.approx(26, abs=1))
    assert "scale=out_color_matrix=bt709:out_range=tv" in film.cmd     # (ffmpeg 7 gets it right without)


def test_film_grab():
    """`grab` writes every frame once and in order, one call late, the last at close(); an edit gets its own frame's
    arguments; and a frame somebody else queued is not taken for the film's."""
    from threepp.lesson.media import FramePipe

    class Renderer:
        now = queued = None

        def read_pixels(self, deferred=False):
            assert deferred
            got, self.queued = self.queued, self.now
            return got

        def flush_pixels(self):
            got, self.queued = self.queued, None
            return got

    class Pipe(FramePipe):
        def __init__(self):
            super().__init__([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"])
            self.got = []

        def write(self, rgb):
            self.got.append(int(rgb[0, 0, 0]))
            super().write(rgb)

    a, b = Renderer(), Renderer()
    a.queued = np.full((2, 2, 3), 99, np.uint8)          # left by a film that was given up
    pipe = Pipe()
    for i in range(6):
        r = a if i < 4 else b                            # the film goes on with another renderer
        r.now = np.full((2, 2, 3), i, np.uint8)
        if i % 2:
            pipe.grab(r, lambda rgb, k: rgb + np.uint8(10 * k), i)
        else:
            pipe.grab(r)
    assert pipe.got == [0, 11, 2, 33, 4]
    assert pipe.close() == 0
    assert pipe.got == [0, 11, 2, 33, 4, 55] and a.queued is None and b.queued is None

    pipe = Pipe()
    pipe.grab(a)
    pipe.abort()
    assert pipe.got == []


def test_film_audio_delay(tmp_path):
    """The sound starts `audio_delay` seconds into the film, as silence in the track itself."""
    import subprocess
    from threepp.lesson import media
    exe = media.ffmpeg_exe()
    if exe is None:
        pytest.skip("no ffmpeg (imageio-ffmpeg or PATH)")
    rate = 16000
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)   # one second, loud from sample 0
    wav = tmp_path / "tone.wav"
    media.write_wav(str(wav), tone, rate)
    frame = np.zeros((48, 64, 3), np.uint8)

    def first_sound(delay):
        out = tmp_path / f"d{int(delay * 1000)}.mp4"
        with lesson.Film(str(out), 64, 48, fps=20, preset="ultrafast", audio=str(wav), audio_delay=delay) as film:
            for _ in range(40):                                                # two seconds of picture
                film.write(frame)
        pcm = subprocess.run([exe, "-loglevel", "error", "-i", str(out), "-vn", "-ac", "1", "-ar", str(rate),
                              "-af", "aresample=async=1:first_pts=0", "-f", "s16le", "-"], capture_output=True, check=True).stdout
        x = np.abs(np.frombuffer(pcm, np.int16).astype(np.float32)) / 32768
        return np.argmax(x > 0.1) / rate

    assert first_sound(0.0) < 0.05
    assert first_sound(0.6) == pytest.approx(0.6, abs=0.05)


def test_media(tmp_path):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)
    p = tmp_path / "a.png"
    lesson.write_png(str(p), img)
    data = p.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, {}
    while pos < len(data):
        n, = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        assert struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(tag + body) & 0xFFFFFFFF
        chunks[tag] = body
        pos += 12 + n
    w, h = struct.unpack(">II", chunks[b"IHDR"][:8])
    raw = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(h, 1 + w * 3)
    assert (w, h) == (5, 7) and not raw[:, 0].any()                   # filter type 0 on every row
    assert np.array_equal(raw[:, 1:].reshape(h, w, 3), img)

    from PIL import Image
    rgba = rng.integers(0, 256, (7, 5, 4), dtype=np.uint8)
    for a in (rgba, rgba[:, :, 0]):                                    # with alpha, and grey
        lesson.write_png(p, a)
        got = np.asarray(Image.open(p))
        assert np.array_equal(got if a.ndim == 3 else got[:, :, 0], a)

    import wave
    with wave.open(str(tmp_path / "two.wav"), "wb") as w2:             # 0.5 and -0.25 in the two channels
        w2.setnchannels(2)
        w2.setsampwidth(2)
        w2.setframerate(8000)
        w2.writeframes(np.tile(np.array([16384, -8192], "<i2"), 800).tobytes())
    sound, rate = lesson.read_wav(str(tmp_path / "two.wav"))
    assert rate == 8000 and len(sound) == 800 and sound == pytest.approx(0.125, abs=1e-4)

    s = tmp_path / "a.srt"
    lesson.write_srt(str(s), [(0.5, 2.25, "Hello."), (61.0, 3725.5, "Spoken, not drawn.", False)])
    assert s.read_text(encoding="utf-8") == ("1\n00:00:00,500 --> 00:00:02,250\nHello.\n\n"
                                             "2\n00:01:01,000 --> 01:02:05,500\nSpoken, not drawn.\n\n")


def test_run_modes(tmp_path, capsys):
    seen = []

    def setup(width, height):
        def render(t, hold):
            seen.append((t, hold))
            return np.full((height, width, 3), int(min(t, 1.0) * 200), np.uint8)
        render.holds = [(1.0, 0.5, "pause")]                       # the picture stands still at 1 s
        return render, [(0.0, 1.2, "First line."), (1.5, 2.0, "Over the title.", False)]

    out = tmp_path / "out"
    notes = []

    def warn(captions):
        notes.append(len(captions))
        return ["a note"]
    lesson.run("demo", 2.0, setup, fps=10, warn=warn, argv=["--no-voice", "--srt", "--outdir", str(out)])
    assert notes == [2] and "[captions] a note" in capsys.readouterr().out
    srt = (out / "demo.srt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:01,700" in srt and "00:00:02,000 --> 00:00:02,500" in srt   # the film clock
    lesson.run("demo", 2.0, setup, fps=10, argv=["--no-voice", "--preview", "--stills", "0.5,1.25", "--outdir", str(out)])
    assert (out / "demo_still_000.50.png").exists() and (out / "demo_still_001.25.png").exists()
    assert seen[-1] == (1.0, ("pause", pytest.approx(0.5)))         # film time 1.25 is halfway through the hold
    lesson.run("demo", 2.0, setup, fps=10, argv=["--no-voice", "--preview", "--sheet", "--every", "1", "--outdir", str(out)])
    assert (out / "demo_sheet.png").exists()
    gate = tmp_path / "gate"
    lesson.run("demo", 2.0, setup, fps=10, argv=["--no-voice", "--preview", "--gate", str(gate), "--outdir", str(out)])
    rec = json.loads((gate / "demo.voice.json").read_text(encoding="utf-8"))
    assert rec["voice"] is None and rec["film_duration"] == pytest.approx(2.5) and rec["holds"] == [[1.0, 0.5, "pause"]]
    assert rec["captions"][1]["drawn"] is False and rec["captions"][1]["film_start"] == pytest.approx(2.0)
    assert len(list((gate / "stills").glob("*.png"))) == 2 and (gate / "demo_sheet.png").exists()
    assert (gate / "demo.srt").read_text(encoding="utf-8") == srt


def test_run_with_captions_at_the_end(tmp_path, monkeypatch, capsys):
    from threepp.lesson import cli

    class Film(list):
        path = "film"

        def __init__(self, *args, **kw):
            super().__init__()

        def __enter__(self):
            films.append(self)
            return self

        def __exit__(self, *exc):
            pass
        write = list.append

    class Voice:
        RATE, words = lesson.Narration.RATE, None

        def __init__(self, *args, **kw):
            pass

        def clip(self, text):
            return np.full(Voice.RATE, 0.5, np.float32)
    films = []
    monkeypatch.setattr(cli, "Film", Film)
    monkeypatch.setattr(cli, "Narration", Voice)

    def film(duration, caption, *argv):
        lesson.run("end", duration, lambda w, h: (lambda t: np.zeros((h, w, 3), np.uint8), [caption]), fps=10,
                   argv=["--outdir", str(tmp_path), *argv])
        return len(films[-1]) / 10 if films else None
    # a 1 s line in the last tenth of a second: the film waits until it is said, from VOICE_LEAD into the caption
    assert film(3.0, (2.9, 3.0, "Last words.")) == pytest.approx(2.9 + lesson.VOICE_LEAD + 1.0 + 0.05, abs=0.1)
    assert "ends before this line" not in capsys.readouterr().out
    assert film(3.0, (3.0, 3.5, "Too late.")) == 3.0
    assert "ends before this line has been said: 'Too late.'" in capsys.readouterr().out
    film(0.4, (0.0, 0.3, "Short."), "--sheet", "--no-voice")
    assert (tmp_path / "end_sheet.png").exists()


def test_tube_faces_outwards():
    t = np.linspace(0.0, 6.0, 40)
    pos, nrm, idx = lesson.tube_arrays(np.c_[np.cos(t), np.sin(t), 0.2 * t], 0.05)
    a, b, c = pos[idx.reshape(-1, 3)].transpose(1, 0, 2)
    assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), nrm[idx[::3]]) > 0).all()


def test_set_pose_near_a_half_turn():
    """A float32 matrix of a turn by about 90 or 180 degrees comes back as that turn."""
    from threepp.vision.targets import rodrigues
    obj, M = tp.Object3D(), np.eye(4)
    axes = [np.eye(3)[i] * s for i in range(3) for s in (1, -1)] + [np.array([0.6, 0.0, 0.8]), np.array([0.48, 0.6, -0.64])]
    for axis in axes:
        for angle in (90.0, 179.0, 179.9, 179.99, 180.0, 180.01):
            M[:3, :3] = np.float32(rodrigues(np.radians(angle) * axis))
            lesson.set_pose(obj, M)
            obj.update_matrix_world(True)
            assert np.abs(obj.matrix_world.to_numpy() - M).max() < 1e-5, (axis, angle)


def test_stage_and_hud_render(renderer):
    kept = (renderer.tone_mapping, renderer.tone_mapping_exposure, renderer.shadow_map_enabled)
    try:
        st = lesson.Stage(200, 150, renderer=renderer)
        assert st.design == (200, 150)                                 # the Hud below is built at this size
        ball = tp.Mesh(tp.SphereGeometry(0.12, 24, 16), lesson.standard(0xff2020, emissive=0xff2020,
                                                                        emissive_intensity=2.0))
        ball.position.set(0.35, 0.6, 0.0)
        st.scene.add(ball)
        st.look([0.0, 1.0, 3.0], [0.0, 0.5, 0.0], fov=40)
        bare = st.frame(0.0).astype(int)
        assert bare.shape == (150, 200, 3)

        x, y, depth = st.project([0.35, 0.6, 0.0])
        assert depth > 0 and 0 <= x < 200 and 0 <= y < 150
        r, g, b = bare[int(y), int(x)]
        assert r > 150 and r > g + 60 and r > b + 60, f"the ball is not at its projected pixel: {(r, g, b)}"

        ov = lesson.Hud(200, 150)
        ov.begin()
        ov.panel(10, 10, 60, 30, radius=4, fill=0x20ff20, alpha=1.0)
        ov.text(20, 110, "Hi", size=24, color=0xffffff)
        ov.end()
        hud = st.frame(0.0, hud=ov).astype(int)
        assert hud[25, 40, 1] > 200 and abs(hud[25, 40] - bare[25, 40]).max() > 100      # the panel
        assert abs(hud[100:140, 15:60] - bare[100:140, 15:60]).max() > 100                 # the text
        assert np.array_equal(hud[140:, 180:], bare[140:, 180:])                           # the far corner
        assert renderer.auto_clear                                                         # as it was
    finally:
        renderer.tone_mapping, renderer.tone_mapping_exposure, renderer.shadow_map_enabled = kept
