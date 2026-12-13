"""threepp.warm: what an edit does to a running program, and a scene served, looked at, edited and stopped."""
import importlib
import os
import subprocess
import sys
import textwrap
import time

import pytest

from threepp import warm

# Which functions built the scene is known from Python 3.12 on. Before that, every edit may have been to one, and is said to be.
KNOWN = hasattr(sys, "monitoring")


@pytest.fixture
def program(tmp_path, monkeypatch):
    """write(name=text, ...) edits modules in a folder of their own; load(name) imports one as the keeper does."""
    sources = warm.Sources()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    clock = [time.time_ns()]

    def write(**texts):
        for name, text in texts.items():
            f = tmp_path / f"{name}.py"
            f.write_text(textwrap.dedent(text), encoding="utf-8")
            clock[0] += 10**9                                # (two edits within one tick of the file system's clock)
            os.utime(f, ns=(clock[0], clock[0]))
        importlib.invalidate_caches()

    program = type("Program", (), dict(sources=sources, write=staticmethod(write), load=staticmethod(importlib.import_module)))
    yield program
    sources.forget()
    sources.close()


def test_an_edit_reaches_the_objects_there_are(program):
    program.write(wa="""
        LENS = 35
        WIDE = LENS - 10
        BUILDS = []
        BUILDS.append(1)

        class Base:
            def name(self): return "base"

        class Stage(Base):
            zoom = 1
            def __init__(self): self.n = 5; self.hook = self.look
            def look(self): return self.n
            def name(self): return "old " + super().name()
            def gone(self): return 1
            @property
            def double(self): return 2 * self.n

        def lens(): return LENS
    """, wb="""
        from wa import LENS, lens
        import wa
        HALF = wa.LENS / 2
        def both(): return lens(), LENS, HALF
    """)
    wb = program.load("wb")
    wa = sys.modules["wa"]
    with program.sources.building():
        stage = wa.Stage()
    held, cls, builds = wa.lens, wa.Stage, wa.BUILDS
    assert program.sources.refresh() == ([], [])

    program.write(wa="""
        # a comment and other line numbers are no edit
        LENS = 50
        WIDE = LENS - 10
        BUILDS = []
        BUILDS.append(1)

        class Base:
            def name(self): return "base"

        class Stage(Base):
            zoom = 3
            def __init__(self): self.n = 5; self.hook = self.look
            def look(self, more=1): return 100 * self.n + more
            def name(self): return "new " + super().name()
            def added(self): return super().name()
            @property
            def double(self): return 20 * self.n

        def lens(): return -LENS
    """)
    changed, built = program.sources.refresh()
    assert set(changed) == {"wa.LENS", "wa.WIDE", "wa.Stage.zoom", "wa.Stage.look", "wa.Stage.name", "wa.Stage.added", "wa.Stage.gone",
                            "wa.Stage.double", "wa.lens", "wb.LENS", "wb.lens", "wb.HALF"}
    assert built == [] if KNOWN else set(built) <= set(changed)      # its constructor ran, and is as it was
    assert wa.Stage is cls and isinstance(stage, wa.Stage)
    assert stage.look() == 501 and stage.hook() == 501 and stage.zoom == 3 and stage.double == 100
    assert stage.name() == "new base" and stage.added() == "base" and not hasattr(stage, "gone")
    assert wa.lens is held and held() == -50 and wa.WIDE == 40
    assert wb.both() == (-50, 50, 25)
    assert wa.BUILDS is builds and builds == [1]             # what did not change did not run again
    assert program.sources.refresh() == ([], [])


@pytest.mark.skipif(not KNOWN, reason="which functions built the scene is known from Python 3.12 on")
def test_an_edit_to_what_built_the_scene_is_named(program):
    text = """
        SIZE, FOV = {size}, {fov}
        ROUGH = {rough}
        ROUGHER = 2 * ROUGH
        def mesh(): return {mesh}
        def unused(): return {unused}
        class Stage:
            def __init__(self): self.m = mesh() * SIZE + self.part()
            def part(self): return {part}
            def look(self, by=ROUGHER): return FOV * ROUGH + by
            shine = ROUGH + 1
    """
    was = dict(size=1, fov=2, rough=3, mesh=4, unused=5, part=6)
    program.write(wc=textwrap.dedent(text).format(**was), wd="import wc\ndef build(): return wc.Stage()\n")
    with program.sources.building():
        wd = program.load("wd")
        stage = wd.build()
    for edit, used in ((dict(unused=50), []), (dict(rough=30), []), (dict(mesh=40), ["wc.mesh"]), (dict(part=60), ["wc.Stage.part"]),
                       (dict(size=10), ["wc.FOV", "wc.SIZE"])):
        was.update(edit)
        program.write(wc=textwrap.dedent(text).format(**was))
        changed, built = program.sources.refresh()
        assert changed and sorted(built) == used, (edit, changed, built)
    assert stage.look() == 2 * 30 + 60 and stage.shine == 31      # what is worked out from a constant follows it


def test_a_default_that_is_in_an_object_already(program):
    text = "from dataclasses import dataclass\n@dataclass\nclass Fire:\n    speed: float = {}\n    heat: float = 1.0\n    def twice(self): return {} * self.speed\n"
    program.write(wg=text.format(5.0, 2))
    wg = program.load("wg")
    program.write(wg=text.format(6.0, 2))
    assert program.sources.refresh() == (["wg.Fire.speed"], [])           # nobody has one yet
    fire = wg.Fire()
    assert fire.speed == 6.0
    program.write(wg=text.format(7.0, 20))
    changed, built = program.sources.refresh()
    assert changed == ["wg.Fire.speed", "wg.Fire.twice"] and built == ["wg.Fire.speed"]
    assert fire.twice() == 120 and wg.Fire().speed == 7.0 and isinstance(wg.Fire(), type(fire))


def test_a_file_that_does_not_compile_changes_nothing(program):
    program.write(we="def f(): return 1\n", wf="def g(): return 1\n")
    we, wf = program.load("we"), program.load("wf")
    program.write(we="def f(): return 2\n", wf="def g(: return 2\n")
    with pytest.raises(SyntaxError):
        program.sources.refresh()
    assert we.f() == 1 and wf.g() == 1
    program.write(wf="def g(): return 3\n")
    program.sources.refresh()
    assert we.f() == 2 and wf.g() == 3


FILM = """
    import argparse, os, sys, time
    from threepp import warm
    # two modules of one name, as two older films brought together have
    for folder in ("one", "two"):
        sys.modules.pop("parts", None)
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
        if folder not in sys.path: sys.path.insert(0, folder)
        import parts
        assert parts.WHERE == os.path.basename(folder)
    GRADE = 1
    class Stage:
        t = 0
        def close(self): print("closed")
    def arguments(argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--at", type=int, default=0)
        ap.add_argument("--fail", action="store_true")
        ap.add_argument("--slow", action="store_true")
        return ap.parse_args(argv)
    def build(argv):
        print("building", os.getpid())
        return Stage()
    def look(stage, argv):
        a = arguments(argv)
        if a.slow:
            print("slow", flush=True)
            while True: time.sleep(0.05)
        if a.fail: 1 / 0
        if a.at < stage.t: raise warm.Rebuild(f"it is at {stage.t}")
        stage.t = a.at
        print(f"t={stage.t} grade={GRADE} in {os.path.basename(os.getcwd())} {sys.argv[1:]}")
"""


def test_a_scene_served(tmp_path):
    film = tmp_path / "film.py"
    film.write_text(textwrap.dedent(FILM), encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "parts.py").write_text(f"WHERE = '{folder}'\n", encoding="utf-8")
    env = dict(os.environ, THREEPP_WARM_DIR=str(tmp_path / "cards"), GPU_RUN_LOCK_DIR=str(tmp_path / "queue"), PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(warm.__file__))), env.get("PYTHONPATH", "")])
    command = [sys.executable, "-m", "threepp.warm"]

    def ask(*args, code=0, cwd=tmp_path):
        p = subprocess.run([*command, *args], capture_output=True, text=True, env=env, cwd=cwd, timeout=60)
        assert p.returncode == code, p.stdout + p.stderr
        return p.stdout

    assert "nobody serves" in ask("look", str(film), code=3)
    server = subprocess.Popen([*command, "serve", "film.py", "--idle", "2"], env=env, cwd=tmp_path, stdout=subprocess.PIPE, text=True)
    try:
        assert "serving" in server.stdout.readline()
        assert "served already" in ask("serve", str(film), code=1)
        out = ask("look", str(film), "--at", "3", cwd=tmp_path / "elsewhere")
        assert f"building {server.pid}" in out and "t=3 grade=1 in elsewhere ['--at', '3']" in out

        film.write_text(textwrap.dedent(FILM).replace("GRADE = 1", "GRADE = 22"), encoding="utf-8")
        out = ask("look", str(film), "--at", "4")
        assert "edited: film.GRADE" in out and "t=4 grade=22" in out and "building" not in out
        assert ("was built with" in out) != KNOWN

        film.write_text(film.read_text(encoding="utf-8").replace('"building"', '"building it"'), encoding="utf-8")
        for _ in range(2):                                                # said until it is built anew
            out = ask("look", str(film), "--at", "4")
            assert f"was built with {'' if KNOWN else 'film.GRADE, '}film.build as it was before" in out

        out = ask("look", str(film), "--fail", code=1)
        assert "ZeroDivisionError" in out and "the scene is kept" in out
        assert "unrecognized arguments" in ask("look", str(film), "--wrong", code=2)
        assert "building" not in ask("look", str(film), "--at", "5")
        out = ask("look", str(film), "--at", "1")                         # it has run past: a new one
        assert "a new scene: it is at 5" in out and "closed" in out and "building" in out and "t=1" in out
        assert "building" in ask("look", "--fresh", str(film), "--at", "1")

        # a look whose client is gone does not go on
        client = subprocess.Popen([*command, "look", str(film), "--slow"], env=env, cwd=tmp_path, stdout=subprocess.PIPE, text=True)
        while "slow" not in client.stdout.readline():
            assert client.poll() is None
        client.kill()
        client.wait()
        assert "building" in ask("look", str(film), "--at", "2")

        assert "1 stopped" in ask("stop")
        assert server.wait(timeout=30) == 0
        assert not list((tmp_path / "cards").glob("*")) and "nobody serves" in ask("look", str(film), code=3)
    finally:
        server.kill()
        server.wait()
        server.stdout.close()
