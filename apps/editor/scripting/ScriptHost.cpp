
#include "ScriptHost.hpp"

#include "Scripting.hpp"

#include "threepp/extras/editor/ScriptConfig.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>

using namespace threepp;
using namespace threepp::editor;

namespace {

    namespace py = pybind11;

    // Python (and ImGui) read a std::string as UTF-8; path::string() is the ANSI
    // code page on Windows, which is not, as soon as a name holds a non-ASCII letter.
    std::string utf8(const std::filesystem::path& path) {

        const auto text = path.u8string();
        return std::string(text.begin(), text.end());
    }

    // The loader and the discovery rules, in Python because that is where the
    // reflection is. Kept as one string so there is no file to find at runtime —
    // the editor must work from any working directory.
    constexpr const char* kHelperSource = R"PY(
import inspect, os, sys, types

_PREFIX = "_threepp_editor_script_"

def load(path):
    """Compile and run `path` in a brand-new module, and return (module, stem).

    Deliberately NOT importlib: the source loader validates its __pycache__
    entry against (mtime, size), both of which survive a same-second edit that
    happens not to change the length. Editing a script and pressing Play again
    would then re-run the OLD bytecode, which is the one failure this feature
    cannot have. Reading and compiling the file ourselves has no cache to be
    stale.
    """
    path = os.path.abspath(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    name = _PREFIX + stem
    with open(path, "rb") as handle:
        source = handle.read()
    # compile() before touching sys.modules, so a syntax error leaves nothing
    # half-registered behind it.
    code = compile(source, path, "exec")

    mod = types.ModuleType(name)
    mod.__file__ = path
    # Registered while it runs: a class defined here has to be picklable, and
    # anything doing `sys.modules[__name__]` has to find itself.
    sys.modules[name] = mod
    folder = os.path.dirname(path)
    added = bool(folder) and folder not in sys.path
    if added:
        sys.path.insert(0, folder)
    try:
        exec(code, mod.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        if added:
            try:
                sys.path.remove(folder)
            except ValueError:
                pass
    return mod, stem

def _fold(name):
    """A name with its separators dropped, for matching a class to a file.

    Python spells files snake_case and classes CamelCase, so stage_look.py
    holding `class StageLook` is the NORMAL way to write a script, not an edge
    case. Comparing the two literally makes that pair a non-match, and the
    failure lands as "no class named 'stage_look'" - which reads as though the
    class is missing when it is sitting right there, correctly named. Folding
    both sides to letters and digits makes stage_look / stage-look / StageLook
    / stageLook one name, which is what a person means by them.
    """
    return "".join(c for c in name if c.isalnum()).lower()

def _lifecycle(c, *names):
    return any(callable(getattr(c, n, None)) for n in names)

def find_class(mod, stem):
    """The script class: named after the file, else the one that behaves like one."""
    own = [v for v in vars(mod).values()
           if inspect.isclass(v) and getattr(v, "__module__", None) == mod.__name__]

    # Literal match first, so nothing that already resolved resolves differently.
    for c in own:
        if c.__name__.lower() == stem.lower():
            return c

    # Then the same match with separators folded away. Ambiguity here can only
    # come from two classes in one file whose names differ ONLY by punctuation,
    # which is worth refusing rather than picking from.
    folded = _fold(stem)
    if folded:
        named = [c for c in own if _fold(c.__name__) == folded]
        if len(named) == 1:
            return named[0]
        if len(named) > 1:
            raise LookupError(
                "%s.py: %s all match the file name once punctuation is ignored; "
                "rename all but one" % (stem, ", ".join(sorted(c.__name__ for c in named))))

    updaters = [c for c in own if callable(getattr(c, "update", None))]
    if len(updaters) == 1:
        return updaters[0]

    # Nothing updates, so look for a class that is a script in every other way.
    # Strictly a LAST resort - it runs only where the line above found none at
    # all - because a setup script that only implements start() is a real thing
    # and used to be unreachable unless its file name matched exactly.
    if not updaters:
        starters = [c for c in own if _lifecycle(c, "start", "stop")]
        if len(starters) == 1:
            return starters[0]

    if not own:
        raise LookupError("%s.py defines no class" % stem)

    names = ", ".join(sorted(c.__name__ for c in own))
    if not updaters:
        raise LookupError(
            "%s.py: nothing here is the script. Name a class after the file "
            "('%s' works - case and punctuation are ignored) or give exactly one "
            "of them update(). Found: %s" % (stem, _suggest(stem), names))
    raise LookupError(
        "%s.py: several classes define update() (%s); name one after the file - "
        "'%s' works, and so does any spelling of it, since case and punctuation "
        "are ignored" % (stem, names, _suggest(stem)))

def _suggest(stem):
    """The CamelCase a file name is asking for, for an error message."""
    parts = [p for p in "".join(c if c.isalnum() else " " for c in stem).split() if p]
    return "".join(p[:1].upper() + p[1:] for p in parts) or stem

def load_class(path):
    mod, stem = load(path)
    return find_class(mod, stem)

def _module_id(key):
    """A module name component from an arbitrary key (an object uuid)."""
    return "".join(c if c.isalnum() else "_" for c in key)

def load_source(source, key, filename):
    """Compile and run INLINE source in a brand-new module, and return it.

    Same compile-from-text path as load(); inline source simply skips the read.
    The module name is derived from the object, so two objects carrying
    different inline scripts never share module state, and `filename` is what
    every traceback line from this script will name - which is why it says
    which object the code belongs to.
    """
    name = _PREFIX + "inline_" + _module_id(key)
    code = compile(source, filename, "exec")
    mod = types.ModuleType(name)
    mod.__file__ = filename
    sys.modules[name] = mod
    try:
        exec(code, mod.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod

def find_inline_class(mod):
    """The script class of an inline module.

    There is no file name to match, so: the only class if the module defines
    just one (which makes a start()-only inline script work, the same promise
    a named file gets), else the single class defining update(). Several
    candidates is reported, never guessed at.
    """
    own = [v for v in vars(mod).values()
           if inspect.isclass(v) and getattr(v, "__module__", None) == mod.__name__]
    if not own:
        raise LookupError("the inline script defines no class")
    if len(own) == 1:
        return own[0]
    updaters = [c for c in own if callable(getattr(c, "update", None))]
    if len(updaters) == 1:
        return updaters[0]
    if not updaters:
        raise LookupError("the inline script defines several classes and none defines update()")
    raise LookupError("the inline script defines several classes with update(); it must be clear which one to run")

def load_class_source(source, key, filename):
    return find_inline_class(load_source(source, key, filename))

def check_syntax(source, filename):
    """compile() WITHOUT exec: does this text parse, and if not, where?

    Returns "" for valid source. Nothing in the script runs - this is what the
    Script Editor's Apply button uses, and pressing Apply must never execute
    anything.
    """
    try:
        compile(source, filename, "exec")
    except SyntaxError as e:
        where = "line %d" % e.lineno if e.lineno else "syntax error"
        text = (e.text or "").strip()
        message = "%s: %s" % (where, e.msg)
        return message + "\n    " + text if text else message
    except BaseException as e:
        return "%s: %s" % (type(e).__name__, e)
    return ""

# Exact types only. `type(x) is bool` before int matters (bool IS an int), and
# rejecting subclasses keeps an IntEnum or a numpy scalar out of the inspector,
# where it would round-trip through text as something else.
_KINDS = ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"))

def fields(cls):
    """[(name, kind, value)] for the plain data attributes of `cls`."""
    out = []
    index = {}
    for base in reversed(getattr(cls, "__mro__", (cls,))):
        if base is object:
            continue
        for name, value in vars(base).items():
            if name.startswith("_"):
                continue
            kind = None
            for t, k in _KINDS:
                if type(value) is t:
                    kind = k
                    break
            if kind is None:
                continue
            if name in index:
                out[index[name]] = (name, kind, value)
            else:
                index[name] = len(out)
                out.append((name, kind, value))
    return out
)PY";

    // The interpreter, the module scripts see, and the loader helpers.
    //
    // Never destroyed — see the leak below. It therefore has no destructor and
    // no teardown order to get wrong.
    struct Interpreter {

        py::scoped_interpreter interpreter{};
        py::object helpers;
        std::unique_ptr<py::gil_scoped_release> release;

        Interpreter() {

            // Import it here, not lazily. PYBIND11_EMBEDDED_MODULE only adds an
            // inittab entry — the class_ registrations that make py::cast work
            // run when the module body executes, i.e. on first import. Without
            // this, handing a script an object fails with "the bound type does
            // not use std::shared_ptr as its holder type", which is pybind11's
            // way of saying it has never heard of the type at all.
            py::module_::import("threepp");

            // A real module object rather than a bare dict: exec() then gives
            // the helper functions a proper __globals__, so they can see each
            // other and the builtins.
            py::object host = py::module_::import("types").attr("ModuleType")("_threepp_editor_scripting");
            py::exec(kHelperSource, host.attr("__dict__"));
            // Moved, not copied: a reference left in `host` would be dropped at the
            // end of this constructor, after the GIL is let go of.
            helpers = std::move(host);
            // The editor is not a Python program: it holds the GIL only inside
            // a sweep, and never between frames.
            release = std::make_unique<py::gil_scoped_release>();
        }
    };

    // Deliberately leaked, and it stays that way.
    //
    // Finalizing CPython 3.14 from pybind11 3.0.4 access-violates on Windows at
    // process exit — measured with a bare py::scoped_interpreter and nothing
    // else, so it is not the threepp bindings. Nothing is gained by shutting the
    // interpreter down at exit anyway (the OS reclaims the process), and a
    // crash-on-quit is exactly the kind of thing a user notices and reports.
    // One interpreter, started on the first Play that needs it, alive until the
    // process ends.
    Interpreter* g_interpreter = nullptr;
    // Sticky: a failed start is not retried every frame, and the reason is
    // still available to report.
    bool g_startAttempted = false;
    std::string g_startError;

}// namespace


namespace threepp::editor::scripting {

    bool ensureInterpreter(std::string* error) {

        if (g_interpreter) return true;
        if (g_startAttempted) {
            if (error) *error = g_startError;
            return false;
        }
        g_startAttempted = true;

        // Force the PYBIND11_EMBEDDED_MODULE object file into the link. It
        // registers `threepp` as a built-in from a static initializer, which has
        // already run by now — but only if the linker kept the TU.
        registerEmbeddedModule();

        try {
            g_interpreter = new Interpreter();
        } catch (const std::exception& e) {
            g_startError = e.what();
            if (error) *error = g_startError;
            return false;
        } catch (...) {
            g_startError = "unknown failure starting the Python interpreter";
            if (error) *error = g_startError;
            return false;
        }
        return true;
    }

    bool interpreterStarted() {

        return g_interpreter != nullptr;
    }

    py::object helpers() {

        return g_interpreter->helpers;
    }

    py::object loadScriptClass(const std::filesystem::path& path, std::string& className) {

        auto cls = helpers().attr("load_class")(utf8(path));
        className = py::cast<std::string>(cls.attr("__name__"));
        return cls;
    }

    std::string inlineFilename(const std::string& label) {

        return "<inline:" + (label.empty() ? std::string("script") : label) + ">";
    }

    py::object loadInlineScriptClass(const std::string& source, const std::string& key,
                                     const std::string& label, std::string& className) {

        auto cls = helpers().attr("load_class_source")(source, key, inlineFilename(label));
        className = py::cast<std::string>(cls.attr("__name__"));
        return cls;
    }

    py::object exposedFields(const py::object& cls) {

        return helpers().attr("fields")(cls);
    }

    std::string runAuthoringSource(const std::string& source, const std::string& label) {

        std::string error;
        if (!ensureInterpreter(&error)) {
            return error.empty() ? std::string("Python is unavailable") : error;
        }

        py::gil_scoped_acquire gil;
        try {
            py::dict globals;
            // Tracebacks name the code after this, and __name__ being set is what
            // stops a script's `if __name__ == "__main__"` guard from surprising
            // whoever copied it in from a file.
            globals["__name__"] = label;
            globals["__builtins__"] = py::module_::import("builtins");
            py::exec(source, globals);
        } catch (py::error_already_set& e) {
            return describeError(e);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    }

    std::string describeError(py::error_already_set& error) {

        // what() carries type, message and the traceback, and it is the one
        // formatter that cannot itself raise into our lap.
        try {
            return error.what();
        } catch (...) {
            return "unreportable Python error";
        }
    }

    namespace {

        // The half of an inspection that does not care where the class came
        // from. GIL must be held; `load` reports the class and its name.
        Inspection inspectWith(const std::function<py::object(std::string&)>& load) {

            Inspection result;
            try {
                auto cls = load(result.className);
                const auto discovered = py::cast<py::list>(exposedFields(cls));
                for (const auto& entry : discovered) {
                    const auto tuple = py::cast<py::tuple>(entry);
                    ScriptField field;
                    field.name = py::cast<std::string>(tuple[0]);
                    const auto kind = py::cast<std::string>(tuple[1]);
                    if (kind == "bool") {
                        field.type = ScriptField::Type::Bool;
                        field.defaultValue = ScriptConfig::toText(py::cast<bool>(tuple[2]));
                    } else if (kind == "int") {
                        field.type = ScriptField::Type::Int;
                        field.defaultValue = ScriptConfig::toText(py::cast<int>(tuple[2]));
                    } else if (kind == "float") {
                        field.type = ScriptField::Type::Float;
                        field.defaultValue = ScriptConfig::toText(py::cast<float>(tuple[2]));
                    } else {
                        field.type = ScriptField::Type::String;
                        field.defaultValue = ScriptConfig::sanitized(py::cast<std::string>(tuple[2]));
                    }
                    result.fields.push_back(std::move(field));
                }
            } catch (py::error_already_set& e) {
                result.error = describeError(e);
                result.fields.clear();
                result.className.clear();
            } catch (const std::exception& e) {
                result.error = e.what();
                result.fields.clear();
                result.className.clear();
            }
            return result;
        }

    }// namespace

    Inspection inspect(const std::filesystem::path& path) {

        Inspection result;
        if (!ensureInterpreter(&result.error)) return result;

        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) {
            result.error = "file not found: " + utf8(path);
            return result;
        }

        py::gil_scoped_acquire gil;
        return inspectWith([&path](std::string& className) {
            return loadScriptClass(path, className);
        });
    }

    Inspection inspectSource(const std::string& source, const std::string& key,
                             const std::string& label) {

        Inspection result;
        if (!ensureInterpreter(&result.error)) return result;

        // Note that this RUNS the source, exactly as inspect() runs the file:
        // class bodies execute on import, and that is the only way to see what
        // a class exposes. It happens when the inspector draws a script's
        // parameters, never when a scene is opened.
        py::gil_scoped_acquire gil;
        return inspectWith([&](std::string& className) {
            return loadInlineScriptClass(source, key, label, className);
        });
    }

    std::string checkSyntax(const std::string& source, const std::string& label) {

        std::string error;
        if (!ensureInterpreter(&error)) return error;

        py::gil_scoped_acquire gil;
        try {
            return py::cast<std::string>(
                    helpers().attr("check_syntax")(source, inlineFilename(label)));
        } catch (py::error_already_set& e) {
            return describeError(e);
        } catch (const std::exception& e) {
            return e.what();
        }
    }

}// namespace threepp::editor::scripting
