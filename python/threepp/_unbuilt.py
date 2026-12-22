"""What `import threepp` does in a clone of the repository that has not been built.

The examples put the clone's python/ folder first on sys.path, so that they run on the module the
clone was built with. In a clone without one that folder hides the package `pip install threepp`
put in place. Worse, the import does not fail: the folder of type stubs beside this file has the
name of the compiled module, and Python takes a folder without an __init__.py for an empty
namespace package. __init__.py looks for that and calls `use_installed`.
"""
import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
from importlib.util import module_from_spec, spec_from_file_location

_HERE = os.path.dirname(os.path.abspath(__file__))


def use_installed():
    """Put the installed threepp in this package's place, or raise an ImportError that says what is missing."""
    for entry in (e for e in sys.path if isinstance(e, str)):    # Python skips the others too
        folder = os.path.join(os.path.abspath(entry), "threepp")
        init = os.path.join(folder, "__init__.py")
        # (the file first: PathFinder remembers a folder that is not there, also after a pip install puts it there)
        native = PathFinder.find_spec("threepp.threepp", [folder]) if os.path.isfile(init) else None
        if native is None or native.origin is None:
            continue    # no threepp here, or another clone that is not built
        spec = spec_from_file_location("threepp", init, submodule_search_locations=[folder])
        spec._initializing = True    # as importlib does it: an import in another thread waits until it is loaded
        try:
            installed = sys.modules["threepp"] = module_from_spec(spec)
            spec.loader.exec_module(installed)
        finally:
            spec._initializing = False
        version = getattr(installed, "__version__", "a release before 2026.9.6")
        print(f"threepp: {_HERE} is not built for this Python, using {folder} ({version})", file=sys.stderr)
        return
    raise ImportError(_what_is_missing(), name="threepp.threepp", path=_HERE)


def _what_is_missing():
    others = sorted(f for f in os.listdir(_HERE) if f.startswith("threepp.") and f.endswith((".pyd", ".so")))
    built_for = f" (it is built for another one: {', '.join(others)})" if others else ""
    return (f"{_HERE} has no compiled module for this Python{built_for}, and no threepp is installed for it.\n"
            f"  This Python is {sys.executable}, and the module would be threepp{EXTENSION_SUFFIXES[0]}\n"
            "  Install one for it:    python -m pip install threepp    (with `python` being the one above)\n"
            "  Or build this clone:   cmake --build <build folder> --target threepp_py    (see python/README.md)")
