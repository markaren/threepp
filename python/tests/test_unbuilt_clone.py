"""The examples in a clone that is not built: they run on the installed package, or say what is missing.

Each test copies the package's Python files and stubs, which is what a fresh clone holds, and imports
threepp in a Python of its own with that copy first on sys.path, as the examples put it there.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import threepp as tp

SOURCE = Path(__file__).resolve().parents[1] / "threepp"
BUILT = Path(tp.__file__).resolve().parent    # stands in for the installed package


def clone(folder):
    """An unbuilt clone's python/ folder."""
    shutil.copytree(SOURCE, folder / "threepp",
                    ignore=lambda _, names: [n for n in names if not n.endswith((".py", ".pyi")) and "." in n
                                             or n == "__pycache__"])
    return folder


def run(code, *path):
    """Run `code` with `path` first on sys.path, and without site-packages, where a threepp may be installed."""
    return subprocess.run([sys.executable, "-I", "-S", "-c",
                           f"import sys; sys.path[:0] = {[str(p) for p in path]!r}\n{code}"],
                          capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    return clone(tmp_path_factory.mktemp("clone"))


def test_an_unbuilt_clone_runs_on_the_installed_package(fresh):
    p = run("import threepp.vision, threepp as tp\n"
            "from threepp import plot\n"
            "print(tp.__file__, threepp.vision.__file__, plot.__file__, tp._native.__file__, sep='\\n')\n"
            "print(tp.Vector3(1, 2, 3).y, tp.is_vulkan(None), sys.modules['threepp'] is tp)",
            fresh, BUILT.parent)
    assert p.returncode == 0, p.stderr
    *files, values = p.stdout.splitlines()
    assert len(files) == 4 and all(Path(f).resolve().is_relative_to(BUILT) for f in files), files
    assert values == "2.0 False True"
    assert str(fresh / "threepp") in p.stderr and str(BUILT) in p.stderr, "nothing says which package is in use"


def test_a_reload_keeps_the_installed_package(fresh):
    p = run("import importlib, threepp\n"
            "tp = importlib.reload(threepp)\n"
            "from threepp import plot\n"
            "print(tp.__file__, plot.__file__, sep='\\n')", fresh, BUILT.parent)
    assert p.returncode == 0, p.stderr
    assert all(Path(f).resolve().is_relative_to(BUILT) for f in p.stdout.splitlines()), p.stdout


def test_other_threads_wait_for_the_installed_package(fresh):
    p = run("import threading, time\n"
            "def use():\n"
            "    import threepp as tp\n"
            "    tp.Scene, tp.is_vulkan\n"
            "threads = [threading.Thread(target=use) for _ in range(30)]\n"
            "for t in threads: t.start(); time.sleep(0.005)\n"
            "for t in threads: t.join()", fresh, BUILT.parent)
    assert "Error" not in p.stderr, p.stderr


def test_an_unbuilt_clone_alone_says_what_is_missing(fresh, tmp_path):
    p = run("import threepp", fresh, clone(tmp_path))    # (two of them must not hand the import to each other)
    assert p.returncode != 0
    assert "ImportError" in p.stderr and "pip install threepp" in p.stderr and "threepp_py" in p.stderr, p.stderr
    # (os first, as in any Python started without -S: 3.10 imports it to look at a bytes entry, and never gets there)
    p = run("import os; sys.path[1:1] = [None, 3, b'x']\nimport threepp", fresh)
    assert "ImportError" in p.stderr, "a sys.path entry that is not a string hides the message: " + p.stderr


def test_a_clone_built_for_another_python_names_what_it_has(tmp_path):
    clone(tmp_path)
    (tmp_path / "threepp" / "threepp.cp39-win_amd64.pyd").touch()
    p = run("import threepp", tmp_path)
    assert "ImportError" in p.stderr and "threepp.cp39-win_amd64.pyd" in p.stderr, p.stderr


def test_a_built_clone_uses_its_own_build(fresh):
    p = run("import threepp; print(threepp.__file__)", BUILT.parent, fresh)
    assert p.returncode == 0, p.stderr
    assert Path(p.stdout.strip()).resolve().parent == BUILT and not p.stderr
