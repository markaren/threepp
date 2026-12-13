"""A scene that stays built while you try looks at it.

Most of a look at a film's scene goes into building it. Here one process builds it once and keeps it; each look is then
asked of that process, and what you edited in between (the camera, the light, the grade) is taken into it as it stands::

    python -m threepp.warm serve film.py                   # in a terminal of its own; ends after 20 idle minutes
    python -m threepp.warm look film.py --stills 2,6       # as often as you like, from anywhere
    python -m threepp.warm stop                            # before the threepp module is built again: it is in use

The script says which part is which::

    def build(argv):              # the slow part, once; what it returns is kept
        return Stage(...)

    def look(stage, argv):        # one look at it, with the arguments given after the script's name
        ...

    if __name__ == "__main__":    # (python film.py --stills 2,6 goes on working: both, in one go)
        look(build(sys.argv[1:]), sys.argv[1:])

The scene is built at the first look. A look that cannot use the stage it is handed (another picture size; a simulation
that has run past the moment asked for) says ``raise warm.Rebuild("why")`` and gets a new one; ``look --fresh film.py``
asks for that from outside. A stage with a ``close()`` has it called before the next one is built.

What an edit does. Of every module loaded from outside Python's own folders, the statements whose text changed are run
again in the module they belong to: functions and classes take the new code in place, so that the objects of the kept
stage have it too, and a constant that changed takes with it the constants worked out from it. Anything else at the top
of a file is not run again. What the edit does *not* do is build the scene again: where something that built it changed,
the look says so, and ``--fresh`` is the answer: the scene and all your modules anew, as in a new process.

The process holds its memory, the graphics card's included, until it ends. scripts/gpu_run.py knows about that, and the
looks go through it as any other job does (the client waits for the look, so it holds the place in the queue).
"""

from __future__ import annotations

import __future__
import argparse
import ast
import contextlib
import gc
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import types
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path

__all__ = ["Rebuild", "Sources", "serve", "look", "stop"]

HOME = Path(os.environ.get("THREEPP_WARM_DIR") or Path.home() / ".threepp" / "warm")
# where scripts/gpu_run.py looks for what its idle neighbours hold
HELD = Path(os.environ.get("GPU_RUN_LOCK_DIR") or Path.home() / ".threepp" / "gpu_run") / "warm"


class Rebuild(Exception):
    """Raised by a script's ``look``: this stage will not do, build a new one."""


# --------------------------------------------------------------------------- #
# Edits, into a running program
# --------------------------------------------------------------------------- #

_OURS = Path(__file__).resolve().parent
_PYTHON = [Path(p).resolve() for p in {sys.prefix, sys.base_prefix, sys.exec_prefix}]


def _watched(path):
    """Is this a file of the user's: not Python's, not an installed package's, not threepp's own?"""
    p = Path(path).resolve()
    return p.suffix == ".py" and "site-packages" not in p.parts and not any(p.is_relative_to(d) for d in [_OURS, *_PYTHON])


def _assigned(node):
    """The names a statement at the top of a module gives a value."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
    return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}


def _carry(old, new):
    """`old`, turned into `new` where that can be done: whoever holds it has the new code. Else `new`."""
    if isinstance(old, types.FunctionType) and isinstance(new, types.FunctionType):
        # (a wrapper's closure holds the function it wraps, the old one; only a method's reference to its class may stay)
        if old.__code__.co_freevars != new.__code__.co_freevars or set(old.__code__.co_freevars) - {"__class__"}:
            return new
        for name in ("__code__", "__defaults__", "__kwdefaults__", "__doc__"):
            setattr(old, name, getattr(new, name))
        old.__dict__.update(new.__dict__)
        return old
    if type(old) is type and type(new) is type and "__slots__" not in vars(old) and "__slots__" not in vars(new):
        if old.__bases__ != new.__bases__:
            return new
        own = {k: v for k, v in vars(new).items() if k not in _FIXED and not k.startswith("__annotat")}
        for name, value in own.items():
            kept = _carry(vars(old).get(name), value)
            for f in (kept, getattr(kept, "__func__", None), *(getattr(kept, g, None) for g in ("fget", "fset", "fdel"))):
                if isinstance(f, types.FunctionType) and "__class__" in f.__code__.co_freevars:
                    f.__closure__[f.__code__.co_freevars.index("__class__")].cell_contents = old          # what super() asks for
            setattr(old, name, kept)
        for name in set(vars(old)) - set(own) - _FIXED:
            if not name.startswith("__annotat"):
                delattr(old, name)
        return old
    return new


_FIXED = {"__dict__", "__weakref__", "__module__", "__qualname__"}


def _code(thing):
    """The code of a function, or of the one in a method or property; None for anything else."""
    return getattr(getattr(thing, "__func__", None) or getattr(thing, "fget", None) or thing, "__code__", None)


def _evaluated(node):
    """The expressions a statement works out when it runs: a value, a function's defaults, those of a class's body."""
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return [node.value] if node.value is not None else []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None), *node.decorator_list]
    if isinstance(node, ast.ClassDef):
        return [*node.bases, *node.decorator_list, *(e for n in node.body for e in _evaluated(n))]
    return []


def _members(node):
    """What a class statement says of each name in it, and (under "") of itself."""
    out = {"": ast.dump(ast.ClassDef(node.name, node.bases, node.keywords, [], node.decorator_list))}
    for n in node.body:
        for name in {n.name} if isinstance(n, _DEFINITIONS) else _assigned(n):
            out[name] = out.get(name, "") + ast.dump(n)
    return out


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class Sources:
    """The text every module of the user's was loaded from, and the functions that ran while the scene was built."""

    def __init__(self):
        self.loaded = []                                                  # [module, path, text, stamp], imported ones before importers
        self.built_by = set()
        loader = importlib.machinery.SourceFileLoader
        run, loaded = loader.exec_module, self.loaded

        def exec_module(self_, module):
            mine = _watched(self_.path)
            if mine:
                stamp, text = _stamp(self_.path), Path(self_.path).read_bytes()
            run(self_, module)
            if mine:
                loaded.append([module, self_.path, text, stamp])
        loader.exec_module = exec_module
        self._restore = lambda: setattr(loader, "exec_module", run)

    def close(self):
        self._restore()

    def forget(self):
        """Every module of the user's out of the program: the next import reads them anew."""
        mine = {id(rec[0]) for rec in self.loaded}
        for name in [n for n, m in sys.modules.items() if id(m) in mine]:
            del sys.modules[name]
        self.loaded.clear()

    @contextlib.contextmanager
    def building(self):
        """Note which functions of the user's run inside the block."""
        self.built_by = set()
        mon = getattr(sys, "monitoring", None)                            # (Python 3.12)
        tool = next((i for i in (3, 4) if mon.get_tool(i) is None), None) if mon else None
        if tool is None:
            self.built_by = None                                          # not known: then any function may have
            yield
            return
        paths = {}

        def start(code, _):
            name = code.co_filename
            if name not in paths:
                paths[name] = _watched(name) if name.endswith(".py") else False
            if paths[name] and code.co_flags & inspect.CO_OPTIMIZED:       # (a function: not a module's or a class's own text)
                self.built_by.add(code)
            return mon.DISABLE                                            # once is enough
        mon.use_tool_id(tool, "threepp.warm")
        mon.register_callback(tool, mon.events.PY_START, start)
        mon.set_events(tool, mon.events.PY_START)
        try:
            yield
        finally:
            mon.set_events(tool, 0)
            mon.register_callback(tool, mon.events.PY_START, None)
            mon.free_tool_id(tool)

    def refresh(self):
        """Take in what was edited: (what changed, what of it the scene was built with), as names. A file that does
        not compile raises its SyntaxError and leaves the program as it was."""
        edits = []
        for rec in self.loaded:
            module, path, text, stamp = rec
            now = _stamp(path)
            if now is None or now == stamp:
                continue
            new = Path(path).read_bytes()
            edits.append((rec, new, now, ast.parse(new, path) if new != text else None))
        changed, built, given = [], [], {}                                # given: module -> names with another value now
        for rec, new, now, tree in edits:
            if tree is not None:
                self._take(rec[0], rec[1], ast.parse(rec[2]), tree, changed, built, given)
            rec[2], rec[3] = new, now
        # constants worked out, in files that were not edited, from ones that were
        for module, path, text, _ in self.loaded:
            if given and module not in given:
                tree = ast.parse(text)
                self._take(module, path, tree, tree, changed, built, given)
        return changed, built

    def _take(self, module, path, was, tree, changed, built, given):
        space = module.__dict__
        before = {ast.dump(n) for n in was.body}
        classes = {n.name: n for n in was.body if isinstance(n, ast.ClassDef)}
        mine = given.setdefault(module, set())

        def uses_a_new_value(node):
            if isinstance(node, ast.ImportFrom):
                name = node.module or ""
                if node.level:
                    name = importlib.util.resolve_name("." * node.level + name, module.__package__)
                return any(a.name in given.get(sys.modules.get(name), ()) for a in node.names)
            for n in (n for e in _evaluated(node) for n in ast.walk(e)):
                if isinstance(n, ast.Name) and n.id in mine:
                    return True
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                    other = space.get(n.value.id)
                    if isinstance(other, types.ModuleType) and n.attr in given.get(other, ()):
                        return True
            return False

        flags = __future__.annotations.compiler_flag if any(
            isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names) for n in tree.body) else 0
        for node in tree.body:
            if ast.dump(node) in before and not uses_a_new_value(node):
                continue
            names = {node.name} if isinstance(node, _DEFINITIONS) else _assigned(node)
            old = {n: space.get(n) for n in names}
            what = sorted(names) or [f"line {node.lineno}"]
            if isinstance(node, ast.ClassDef) and node.name in classes and isinstance(old[node.name], type):
                was_, now = _members(classes[node.name]), _members(node)
                edited = sorted(n for n in was_.keys() | now.keys() if was_.get(n) != now.get(n))
                what = [f"{node.name}.{n}" if n else node.name for n in edited] or what
                used = [w for w, n in zip(what, edited) if self._built_with_member(module, path, old[node.name], n)]
            elif isinstance(node, _DEFINITIONS):
                used = what if self._built_with(old[node.name]) else []
            else:
                used = what if names and self._built_reading(module, path, names) else []
            exec(compile(ast.Module([node], []), path, "exec", flags, dont_inherit=True), space)
            if isinstance(node, _DEFINITIONS):
                space[node.name] = _carry(old[node.name], space[node.name])
                if old[node.name] is not None and space[node.name] is not old[node.name]:
                    mine.add(node.name)                                   # (whoever imported it has to take the new one)
            else:
                mine |= names
            changed += [f"{module.__name__}.{w}" for w in what]
            built += [f"{module.__name__}.{w}" for w in used]
        if not mine:
            del given[module]

    def _built_with(self, thing):
        """Did this function, or one of these, run while the scene was built?"""
        if self.built_by is None:
            return thing is not None
        if isinstance(thing, type):
            thing = vars(thing)
        if isinstance(thing, (dict, types.MappingProxyType)):
            return any(self._built_with(v) for v in thing.values() if not isinstance(v, (dict, types.MappingProxyType)))
        return _code(thing) in self.built_by

    def _built_reading(self, module, path, names):
        """Did a function that reads one of these names of `module` run while the scene was built?"""
        if self.built_by is None:
            return True
        spaces = {p: m.__dict__ for m, p, _, _ in self.loaded}
        for code in self.built_by:
            if not names & set(code.co_names):
                continue
            space = spaces.get(code.co_filename, {})
            if code.co_filename == path or any(space.get(n) is module for n in code.co_names) or any(
                    n in space and space[n] is module.__dict__.get(n) for n in names & set(code.co_names)):
                return True
        return False

    def _built_with_member(self, module, path, cls, name):
        """A method built the scene if it ran then, a value if something that ran then reads it, a class if any of it ran.
        A dataclass's default is in every object made of it already, and an edit of it does not reach those."""
        if name in getattr(cls, "__dataclass_fields__", ()):
            return any(type(o) is cls for o in gc.get_objects())
        thing = vars(cls).get(name) if name else cls
        return self._built_with(thing) if not name or _code(thing) else self._built_reading(module, path, {name})


def _stamp(path):
    try:
        s = os.stat(path)
    except OSError:
        return None                                                       # (between an editor's delete and its rename)
    return s.st_mtime_ns, s.st_size


# --------------------------------------------------------------------------- #
# The process that keeps the scene
# --------------------------------------------------------------------------- #

def _card(script):
    """The file a serving process leaves its address in."""
    path = os.path.normcase(str(Path(script).resolve()))
    return HOME / f"{Path(script).stem}_{hashlib.sha256(path.encode()).hexdigest()[:12]}.json"


def _video_memory():
    """The graphics card's memory in use (MiB), or None where nvidia-smi does not say."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return int(out.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class _Out:
    """sys.stdout during a look: to whoever asked, and to the serving process's own terminal."""

    def __init__(self, conn, own):
        self.conn, self.own = conn, own

    def write(self, s):
        if s:
            self.own.write(s)
            _send(self.conn, out=s)
        return len(s)

    def flush(self):
        self.own.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.own, name)


def _send(conn, **message):
    try:
        conn.send_bytes(json.dumps(message).encode())
    except (OSError, ValueError):
        pass                                                              # gone; its watcher ends the look


class _Keeper:
    def __init__(self, script):
        self.path = Path(script).resolve()
        self.sources, self.search = Sources(), list(sys.path)
        self.module = self.stage = self.before = None
        self.stale = set()                                                # what was edited since, of what the stage was built with
        self.held = HELD / f"warm_{os.getpid()}.txt"

    def drop(self):
        stage, self.stage = self.stage, None
        if stage is not None and hasattr(stage, "close"):
            stage.close()
        del stage
        gc.collect()

    def build(self, argv):
        """The script and all it imports as they read now, and a new stage."""
        self.drop()
        self.module = None
        self.stale.clear()
        self.sources.forget()
        began, self.before = time.perf_counter(), _video_memory()
        with self.sources.building():
            sys.path[:] = [str(self.path.parent), *self.search]           # (without what the script put there the last time)
            module = importlib.import_module(self.path.stem)
            for name in ("build", "look"):
                if not callable(getattr(module, name, None)):
                    raise AttributeError(f"{self.path.name} has no {name}(): see python -m pydoc threepp.warm")
            self.stage = module.build(argv)
        self.module = module
        print(f"[warm] built in {time.perf_counter() - began:.1f} s", flush=True)

    def look(self, argv, fresh):
        if self.module is None or fresh:
            self.build(argv)
        else:
            changed, built = self.sources.refresh()
            if changed:
                print(f"[warm] edited: {', '.join(changed)}")
            self.stale |= set(built)
            if self.stale:
                print(f"[warm] the scene was built with {', '.join(sorted(self.stale))} as it was before: --fresh builds it anew")
        began = time.perf_counter()
        try:
            self.module.look(self.stage, argv)
        except Rebuild as why:
            print(f"[warm] a new scene: {why}", flush=True)
            again = True
        else:
            again = False
        if again:                                                         # (not in the handler: its traceback holds the old stage)
            self.build(argv)
            began = time.perf_counter()
            self.module.look(self.stage, argv)
        print(f"[warm] looked in {time.perf_counter() - began:.1f} s", flush=True)

    def tell_the_queue(self):
        """What an idle scene holds of the graphics card, for gpu_run's check that nobody else is using it."""
        now = _video_memory()
        if self.module is None or now is None or self.before is None:
            self.held.unlink(missing_ok=True)
            return
        self.held.parent.mkdir(parents=True, exist_ok=True)
        self.held.write_text(str(max(now - self.before, 0)), encoding="utf-8")

    def answer(self, conn, ask):
        """One look, its output and its exit code sent to the client."""
        code, done, here, argv0 = 0, threading.Event(), os.getcwd(), sys.argv
        own = sys.stdout, sys.stderr

        def watch():
            """A client that goes away (stopped, or timed out by the queue) has given its place up: so does its look."""
            try:
                conn.recv_bytes()
            except (EOFError, OSError):
                if not done.is_set():
                    import _thread
                    _thread.interrupt_main()
        threading.Thread(target=watch, daemon=True).start()
        try:
            os.chdir(ask["cwd"])
            sys.argv = [str(self.path), *ask["argv"]]
            sys.stdout, sys.stderr = _Out(conn, own[0]), _Out(conn, own[1])
            self.look(ask["argv"], ask["fresh"])
        except SystemExit as e:                                           # (argparse)
            code = e.code if isinstance(e.code, int) else 0 if e.code is None else 1
            if isinstance(e.code, str):
                print(e.code)
        except KeyboardInterrupt:
            print("[warm] stopped; the scene is let go")
            code = 130
        except Exception:
            traceback.print_exc()
            if self.module is not None:
                print("[warm] the scene is kept", file=sys.stderr)
            code = 1
        finally:
            done.set()
            sys.stdout, sys.stderr = own
            sys.argv = argv0
            os.chdir(here)
        if code == 130:                                                   # (stopped anywhere: what state it is in, nobody knows)
            self.drop()
            self.module = None
        with contextlib.suppress(Exception):
            self.tell_the_queue()
        _send(conn, exit=code)


def serve(script, idle=20.0):
    """Keep `script`'s scene until `stop()`, or `idle` minutes after the last look."""
    card = _card(script)
    if _ask_card(card) is not None:
        print(f"[warm] {script} is being served already")
        return 1
    if not Path(script).is_file():
        print(f"[warm] no such file: {script}")
        return 2
    HOME.mkdir(parents=True, exist_ok=True)
    key = os.urandom(24)
    asked = queue.Queue()
    keeper = _Keeper(script)
    with Listener(authkey=key) as listener:
        def accept():
            while True:
                try:
                    conn = listener.accept()
                    asked.put((conn, json.loads(conn.recv_bytes())))
                except (OSError, EOFError, AuthenticationError, ValueError):
                    if card_is_gone.is_set():
                        return
        card_is_gone = threading.Event()
        threading.Thread(target=accept, daemon=True).start()
        card.write_text(json.dumps({"address": listener.address, "key": key.hex(), "pid": os.getpid(), "script": str(Path(script).resolve())}), encoding="utf-8")
        print(f"[warm] serving {script}; the scene is built at the first look", flush=True)
        last = time.monotonic()
        try:
            while True:
                try:
                    conn, ask = asked.get(timeout=1.0)                    # (a longer wait does not hear Ctrl+C on Windows)
                except queue.Empty:
                    if time.monotonic() - last > 60.0 * idle:
                        print(f"[warm] nobody looked for {idle:g} minutes")
                        break
                    continue
                if ask["do"] == "stop":
                    _send(conn, exit=0)
                    break
                if ask["do"] == "look":
                    keeper.answer(conn, ask)
                    last = time.monotonic()
                else:
                    _send(conn, exit=0)
        except KeyboardInterrupt:
            pass
        finally:
            card_is_gone.set()
            card.unlink(missing_ok=True)
            keeper.held.unlink(missing_ok=True)
            keeper.drop()
            keeper.sources.close()
    return 0


# --------------------------------------------------------------------------- #
# Those who ask it
# --------------------------------------------------------------------------- #

def _ask_card(card, do="hello", **ask):
    """The connection to the process that left this card, with the request sent; None when there is no such process."""
    try:
        c = json.loads(card.read_text(encoding="utf-8"))
        conn = Client(c["address"], authkey=bytes.fromhex(c["key"]))
    except (OSError, ValueError, KeyError, EOFError, AuthenticationError):
        card.unlink(missing_ok=True)                                      # (it died without cleaning up)
        return None
    conn.send_bytes(json.dumps({"do": do, **ask}).encode())
    return conn


def _listen(conn):
    """Print what comes, until the exit code."""
    while True:
        try:
            m = json.loads(conn.recv_bytes())
        except (EOFError, OSError):
            print("[warm] the serving process ended")
            return 1
        if "exit" in m:
            return m["exit"]
        sys.stdout.write(m["out"])
        sys.stdout.flush()


def look(script, argv=(), fresh=False):
    """One look through the process that serves `script`. Returns its exit code."""
    conn = _ask_card(_card(script), "look", argv=list(argv), fresh=bool(fresh), cwd=os.getcwd())
    if conn is None:
        print(f"[warm] nobody serves {script}: start  python -m threepp.warm serve {script}  in a terminal of its own")
        return 3
    return _listen(conn)


def stop(script=None):
    """End the process that serves `script`, or all of them. Returns how many there were."""
    n = 0
    for card in [_card(script)] if script else sorted(HOME.glob("*.json")):
        conn = _ask_card(card, "stop")
        if conn is not None:
            _listen(conn)
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m threepp.warm", description="Keep a film's scene built between looks.")
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("serve", help="keep a script's scene (runs until stopped or idle)")
    p.add_argument("script")
    p.add_argument("--idle", type=float, default=20.0, help="minutes without a look after which it ends (default 20)")
    p = sub.add_parser("look", help="one look: what follows the script's name goes to its look()")
    p.add_argument("--fresh", action="store_true", help="build the scene anew first")
    p.add_argument("script")
    p.add_argument("argv", nargs=argparse.REMAINDER)
    p = sub.add_parser("stop", help="end the process that serves a script, or all of them")
    p.add_argument("script", nargs="?")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    if a.do == "serve":
        return serve(a.script, a.idle)
    if a.do == "look":
        return look(a.script, a.argv, a.fresh)
    print(f"[warm] {stop(a.script)} stopped")
    return 0


if __name__ == "__main__":
    # (the script imports threepp.warm for Rebuild: the same module, not this one under the name __main__)
    from threepp.warm import main as _main
    sys.exit(_main())
