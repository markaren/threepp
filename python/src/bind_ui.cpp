// threepp.ui: the native user interface (threepp/ui) — panels, controls and
// labels over the picture, written with CSS, on GLRenderer and VulkanRenderer.
//
//   ui = tp.ui.Document(canvas)
//   panel = ui.add(tp.ui.Panel("Vehicle"))
//   panel.slider("Speed", vehicle, "speed", 0, 10)
//   panel.button("Stop", vehicle.stop)
//   def animate():
//       renderer.render(scene, camera); ui.render(renderer)
//   canvas.animate(animate)
#include "bindings.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/cameras/Camera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/extras/core/Font.hpp"
#include "threepp/input/KeyFromName.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/ui.hpp"
#include "threepp/utils/Log.hpp"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace threepp;

namespace {

    namespace py = pybind11;

    constinit log::Category kLog{"python.ui"};

    constexpr const char* kPlotDoc =
            "window > 0 shows the last `window` units of x and drops older samples. legend_values puts each series' "
            "newest y beside its name.";

    std::shared_ptr<ui::Plot> plot(const std::string& title, const std::string& xLabel, const std::string& yLabel, double window,
                                   bool legendValues, bool xTickLabels, float lineWidth) {
        return std::make_shared<ui::Plot>(ui::Plot::Options{.title = title,
                                                            .xLabel = xLabel,
                                                            .yLabel = yLabel,
                                                            .window = window,
                                                            .legendValues = legendValues,
                                                            .xTickLabels = xTickLabels,
                                                            .lineWidth = lineWidth});
    }

    ui::Dock::Side side(const std::optional<std::string>& name) {
        if (!name) return ui::Dock::Side::None;
        if (*name == "left") return ui::Dock::Side::Left;
        if (*name == "right") return ui::Dock::Side::Right;
        if (*name == "bottom") return ui::Dock::Side::Bottom;
        throw py::value_error("a side of a Dock is 'left', 'right', 'bottom' or None, not '" + *name + "'");
    }

    std::optional<std::string> name(ui::Dock::Side side) {
        switch (side) {
            case ui::Dock::Side::Left: return "left";
            case ui::Dock::Side::Right: return "right";
            case ui::Dock::Side::Bottom: return "bottom";
            default: return std::nullopt;
        }
    }

    // Something Python held by a C++ handler, which may be destroyed where the
    // GIL is not held.
    std::shared_ptr<py::object> keep(py::object o) {
        return {new py::object(std::move(o)), [](py::object* p) {
                    const py::gil_scoped_acquire gil;
                    delete p;
                }};
    }

    // Runs a call into Python made by an event. Events come through GLFW's C
    // callbacks, which an exception must not cross: it is written to stderr, as
    // one of a Canvas callback is.
    void guarded(const char* where, const std::function<void()>& call) {
        const py::gil_scoped_acquire gil;
        try {
            call();
        } catch (py::error_already_set& e) {
            e.discard_as_unraisable(where);
        } catch (const std::exception& e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
            py::error_already_set().discard_as_unraisable(where);
        }
    }

    std::function<void()> action(const py::object& f) {
        if (f.is_none()) return {};
        return [f = keep(f)] { guarded("threepp.ui handler", [&] { (*f)(); }); };
    }

    // How a number reads, from Python: None, "%.1f m/s", or format(value) -> str.
    template<class Widget>
    void setFormat(Widget& widget, const py::object& format) {
        if (format.is_none()) return;
        if (py::isinstance<py::str>(format)) {
            widget.setFormat(format.cast<std::string>());
            return;
        }
        widget.setFormat(std::function<std::string(double)>([f = keep(format)](double v) {
            std::string text;
            guarded("threepp.ui format", [&] { text = py::str((*f)(v)).cast<std::string>(); });
            return text;
        }));
    }

    // As it reads, 0.3, and not what a double makes of it, 0.30000001192092896.
    py::object python(float value) {
        for (const int digits : {6, 7, 8}) {
            char* text = PyOS_double_to_string(value, 'g', digits, 0, nullptr);
            if (!text) throw py::error_already_set();
            const double read = PyOS_string_to_double(text, nullptr, nullptr);
            PyMem_Free(text);
            if (static_cast<float>(read) == value) return py::float_(read);
        }
        return py::float_(value);
    }

    template<class T>
    py::object python(const T& value) { return py::cast(value); }

    // The same where `before` is now: in the place of an int a whole number stays one.
    template<class T>
    py::object python(const T& value, [[maybe_unused]] const py::object& before) {
        if constexpr (std::is_floating_point_v<T>) {
            if (PyIndex_Check(before.ptr()) && !PyBool_Check(before.ptr()) && std::isfinite(value) && value == std::floor(value)) {
                return py::reinterpret_steal<py::object>(PyLong_FromDouble(value));
            }
        }
        return python(value);
    }

    template<class T>
    std::function<void(T)> listener(const py::object& f) {
        if (f.is_none()) return {};
        return [f = keep(f)](T value) { guarded("threepp.ui handler", [&] { (*f)(python(value)); }); };
    }

    // As Python writes it, for an error, and not all of something long.
    std::string shown(const py::object& o) {
        const py::str text = py::repr(o);
        if (py::len(text) <= 60) return text.cast<std::string>();
        return py::str(text[py::slice(0, 57, 1)]).cast<std::string>() + "...";
    }

    // How a control is added, for the error when it was done another way.
    struct Call {

        const char* control;
        const std::string& row;
        const char* bound;// to a variable
        const char* alone;// with a value and no variable

        [[nodiscard]] std::string name() const { return std::string(control) + " '" + row + "'"; }

        // Dear ImGui's slider("Speed", car.speed, 0, 10) ends here: a value where the variable should be.
        [[noreturn]] void refuse(const py::object& target, const py::object& attribute) const {
            throw py::type_error(name() + " was given " + shown(target) + (attribute.is_none() ? "" : " and " + shown(attribute)) +
                                 ". It takes an object and the name of its attribute, as in " + bound +
                                 ", or a value and the rest by name, as in " + alone);
        }
    };

    template<class T>
    constexpr const char* kWanted = "a number";
    template<>
    constexpr const char* kWanted<bool> = "True or False";
    template<>
    constexpr const char* kWanted<int> = "the index of an option";
    template<>
    constexpr const char* kWanted<std::string> = "a str";
    template<>
    constexpr const char* kWanted<Color> = "a Color";

    // What a control is bound to: an attribute of an object, an entry of a dict,
    // or nothing, when `target` is the value itself.
    template<class T>
    struct Target {

        T value;
        std::optional<ui::Binding<T>> binding;

        Target(const Call& call, const py::object& target, const py::object& name) {
            if (name.is_none()) {
                try {
                    value = target.cast<T>();
                } catch (const py::cast_error&) {
                    call.refuse(target, name);
                }
                return;
            }
            const bool item = py::isinstance<py::dict>(target);
            if (!item && !py::isinstance<py::str>(name)) call.refuse(target, name);
            const auto object = keep(target), key = keep(name);
            const auto get = [object, key, item]() -> py::object {
                if (item) return (*object)[*key];
                return object->attr(key->cast<std::string>().c_str());
            };
            const py::object first = get();
            try {
                value = first.template cast<T>();
            } catch (const py::cast_error&) {
                throw py::type_error(call.name() + ": " + shown(name) + " is " + shown(first) + ", and not " + kWanted<T>);
            }
            const auto last = std::make_shared<T>(value);
            binding.emplace(
                    [get, last]() -> T {
                        guarded("threepp.ui binding", [&] { *last = get().template cast<T>(); });
                        return *last;
                    },
                    [object, key, item, get](const T& v) {
                        guarded("threepp.ui binding", [&] {
                            const py::object now = python(v, get());
                            if (item) (*object)[*key] = now;
                            else py::setattr(*object, key->cast<std::string>().c_str(), now);
                        });
                    });
        }
    };

    constexpr const char* kBoundDoc =
            " Bound: target is an object (or a dict) and attribute the name in it, which the control shows every frame "
            "and writes when used. Otherwise target is the first value, and attribute is left out.";

    const std::map<std::string, ui::InputEvent::Type>& eventTypes() {
        using T = ui::InputEvent::Type;
        static const std::map<std::string, T> types{
                {"pointerdown", T::PointerDown}, {"pointerup", T::PointerUp}, {"pointermove", T::PointerMove}, {"pointerenter", T::PointerEnter}, {"pointerleave", T::PointerLeave}, {"click", T::Click}, {"dblclick", T::DoubleClick}, {"wheel", T::Wheel}, {"keydown", T::KeyDown}, {"keyup", T::KeyUp}, {"text", T::Text}, {"focus", T::Focus}, {"blur", T::Blur}, {"change", T::Change}, {"editbegin", T::EditBegin}, {"editend", T::EditEnd}};
        return types;
    }

    ui::InputEvent::Type eventType(const std::string& name) {
        const auto it = eventTypes().find(name);
        if (it == eventTypes().end()) {
            std::string known;
            for (const auto& [n, t] : eventTypes()) known += (known.empty() ? "" : ", ") + n;
            throw py::value_error("unknown event '" + name + "'; there are " + known);
        }
        return it->second;
    }

    // What a handler gets: a copy, which it may keep, and what it happened to with it.
    struct PyEvent: ui::InputEvent {
        explicit PyEvent(const InputEvent& e): InputEvent(e), held(e.target ? e.target->shared_from_this() : nullptr) {}
        std::shared_ptr<ui::Element> held;
    };

    std::tuple<float, float, float, float> box(const ui::Rect& r) { return {r.x, r.y, r.w, r.h}; }

    ui::Rgba color(const py::object& c) {
        if (py::isinstance<py::str>(c)) {
            const auto text = c.cast<std::string>();
            const auto v = ui::Rgba::parse(text);
            if (!v) throw py::value_error("'" + text + "' is not a colour");
            return *v;
        }
        if (py::isinstance<py::int_>(c)) return ui::Rgba::hex(c.cast<std::uint32_t>());
        if (py::isinstance<Color>(c)) return ui::Rgba::fromColor(c.cast<Color>());
        const auto v = c.cast<std::vector<float>>();
        if (v.size() != 3 && v.size() != 4) throw py::value_error("a colour has three or four channels");
        return {v[0], v[1], v[2], v.size() == 4 ? v[3] : 1.f};
    }

    using Point = std::pair<float, float>;

    Vector2 vec(const Point& p) { return {p.first, p.second}; }

    std::vector<Vector2> vecs(const std::vector<Point>& points) {
        std::vector<Vector2> out;
        out.reserve(points.size());
        for (const auto& p : points) out.emplace_back(p.first, p.second);
        return out;
    }

    ui::Rect rect(const std::tuple<float, float, float, float>& r) {
        return {std::get<0>(r), std::get<1>(r), std::get<2>(r), std::get<3>(r)};
    }

    // The painter of a Drawing, good while its callback runs.
    struct PyPainter {
        ui::Painter* painter;
        [[nodiscard]] ui::Painter& get() const {
            if (!painter) throw std::runtime_error("a Painter draws only inside the Drawing callback it was given to");
            return *painter;
        }
    };

    Renderer& rendererOf(const py::object& h) {
        if (Renderer* vk = threepp_py::py_vulkan_native_renderer(h)) return *vk;
        return h.cast<GLRenderer&>();
    }

    py::array_t<std::uint8_t> picture(ui::Document& ui, const py::object& background) {
        const auto& list = ui.update(0.f);
        const int w = static_cast<int>(list.width), h = static_cast<int>(list.height);
        std::vector<unsigned char> rgba(static_cast<size_t>(w) * h * 4, 0);
        if (!background.is_none()) {
            const std::uint32_t c = color(background).packed();
            for (size_t i = 0; i < rgba.size(); i += 4) std::memcpy(&rgba[i], &c, 4);
        }
        list.rasterize(rgba, w, h);
        py::array_t<std::uint8_t> out({h, w, 4});
        std::memcpy(out.mutable_data(), rgba.data(), rgba.size());
        return out;
    }

    // ---- Menus, trees and what is dragged ----

    std::function<void(ui::Menu&)> filler(const py::object& f) {
        if (f.is_none()) return {};
        return [f = keep(f)](ui::Menu& menu) { guarded("threepp.ui menu", [&] { (*f)(py::cast(&menu, py::return_value_policy::reference)); }); };
    }

    // The Python objects that trees show, by the number a ui::Tree knows them by. One
    // table for all trees, for what is dragged from one into something else.
    struct Nodes {
        std::unordered_map<ui::Tree::Id, py::object> objects;
        ui::Tree::Id next{0};
        static Nodes& all() {
            static auto* nodes = new Nodes;// outlives the interpreter's objects on purpose
            return *nodes;
        }
        py::object find(ui::Tree::Id id) const {
            const auto it = objects.find(id);
            return it == objects.end() ? py::object(py::none()) : it->second;
        }
    };

    // The rows are the items of a sequence of Python's, and a column an attribute of
    // them, a key or what a function says of one.
    class PyTable: public ui::Table {

    public:
        explicit PyTable(const py::object& rows) { setRows(rows); }

        void setRows(const py::object& rows) {
            if (!py::isinstance<py::sequence>(rows) || py::isinstance<py::str>(rows)) {
                throw py::type_error("a Table takes the things it has rows for, in a list say, or range(n), and not " + shown(rows));
            }
            rows_ = keep(rows);
            setCount(py::len(rows));
            refresh();
        }

        [[nodiscard]] py::object rows() const { return *rows_; }
        [[nodiscard]] py::object item(size_t row) const { return (*rows_)[py::int_(row)]; }
        // A row that the list has lost since the last frame is none: the table hears of it at its next update.
        [[nodiscard]] bool there(size_t row) const { return row < py::len(*rows_); }
        [[nodiscard]] py::object item(std::optional<size_t> row) const { return row && there(*row) ? item(*row) : py::object(py::none()); }
        [[nodiscard]] py::list items(const std::vector<size_t>& rows) const {
            py::list out;
            for (const size_t row : rows) {
                if (there(row)) out.append(item(row));
            }
            return out;
        }

        [[nodiscard]] size_t indexOf(const py::object& column) {
            if (py::isinstance<py::int_>(column)) {
                const auto i = column.cast<py::ssize_t>();
                if (i < 0 || i >= static_cast<py::ssize_t>(columnCount())) throw py::index_error("the table has " + std::to_string(columnCount()) + " columns");
                return static_cast<size_t>(i);
            }
            for (size_t i = 0; i < columnCount(); ++i) {
                if (py::isinstance<py::str>(column) && this->column(i).name() == column.cast<std::string>()) return i;
            }
            throw py::key_error("the table has no column " + shown(column));
        }

        Column& add(const std::string& name, const py::object& value, int decimals) {
            const bool key = py::isinstance<py::str>(value);
            if (!key && !PyCallable_Check(value.ptr())) {
                throw py::type_error("column '" + name + "' was given " + shown(value) + ". It takes the name of an attribute (or a key) of the rows, "
                                     "as in add_column(\"Rate\", \"rate\"), or a function of a row, as in add_column(\"Rate\", lambda sensor: sensor.rate)");
            }
            auto ask = [this, key, value = keep(value)](size_t row) -> Value {
                const py::object thing = item(row);
                if (!key) return said((*value)(thing));
                if (py::isinstance<py::dict>(thing)) return said(thing[*value]);
                return said(thing.attr(value->cast<std::string>().c_str()));
            };
            if (count() > 0) ask(0);// what is wrong with it is said here, and not in every frame
            return addValues(name, [ask = std::move(ask), told = std::make_shared<bool>(false)](size_t row) {
                Value out;
                const auto call = [&] { out = ask(row); };
                const py::gil_scoped_acquire gil;
                if (!*told) guarded("threepp.ui table", [&] {
                    *told = true;
                    call();
                    *told = false;
                });
                else try {
                    call();
                } catch (const std::exception&) {// once is enough
                }
                return out;
            }, decimals);
        }

        template<class T>
        [[nodiscard]] std::function<T(size_t)> of(const py::object& f, T otherwise) {
            if (f.is_none()) return {};
            return [this, f = keep(f), otherwise](size_t row) {
                T out = otherwise;
                guarded("threepp.ui table", [&] {
                    const py::object said = (*f)(item(row));
                    if constexpr (std::is_same_v<T, bool>) out = py::bool_(said);
                    else out = said.is_none() ? std::string() : py::str(said).cast<std::string>();
                });
                return out;
            };
        }

        void update(float dt) override {
            guarded("threepp.ui table", [&] { setCount(py::len(*rows_)); });
            Table::update(dt);
        }

    private:
        std::shared_ptr<py::object> rows_;

        static Value said(const py::object& o) {
            if (o.is_none()) return {};
            if (!py::isinstance<py::str>(o) && !py::isinstance<py::bool_>(o) && py::hasattr(o, "__float__")) return {"", py::float_(o).cast<double>(), true};
            return {py::str(o).cast<std::string>()};
        }
    };

    class PyTree: public ui::Tree {

    public:
        PyTree(const py::function& children, const py::object& row): ask_(keep(children)) {
            setChildren([this](Id parent) {
                std::vector<Id> ids;
                guarded("threepp.ui tree", [&] {
                    ids = below(parent);
                    if (parent == 0) sweep();
                });
                return ids;
            });
            setRow([row = row.is_none() ? nullptr : keep(row)](Id id, Row& out) {
                guarded("threepp.ui tree", [&] {
                    const py::object node = Nodes::all().find(id);
                    if (!row) {
                        out.text = py::str(node).cast<std::string>();
                        return;
                    }
                    const py::object said = (*row)(node);
                    if (!py::isinstance<py::dict>(said)) {
                        out.text = py::str(said).cast<std::string>();
                        return;
                    }
                    for (const auto& [key, value] : said.cast<py::dict>()) {
                        const auto name = key.cast<std::string>();
                        if (name == "text") out.text = value.cast<std::string>();
                        else if (name == "note") out.note = value.cast<std::string>();
                        else if (name == "tooltip") out.tooltip = value.cast<std::string>();
                        else if (name == "class_name") out.className = value.cast<std::string>();
                        else if (name == "icon") out.icon = value.cast<std::shared_ptr<ui::Svg>>();
                        else if (name == "selected") out.selected = value.cast<bool>();
                        else throw py::value_error("a row has text, icon, note, tooltip, class_name and selected, not '" + name + "'");
                    }
                });
            });
        }

        ~PyTree() override {
            const py::gil_scoped_acquire gil;
            for (const auto& entry : seen_) Nodes::all().objects.erase(entry.first);
            ids_ = py::dict();
        }

        // 0 for None.
        Id idOf(const py::object& node) {
            if (node.is_none()) return 0;
            Id id = 0;
            if (ids_.contains(node)) id = ids_[node].cast<Id>();
            else {
                id = ++Nodes::all().next;
                ids_[node] = id;
                Nodes::all().objects.emplace(id, node);
            }
            seen_[id].round = round_;
            return id;
        }

    private:
        struct Seen {
            unsigned int round{0};
            std::optional<Id> in;// none: it has not come up in the tree yet
        };

        std::shared_ptr<py::object> ask_;
        py::dict ids_;// by equality, so that a string is as good as an object
        std::unordered_map<Id, Seen> seen_;
        unsigned int round_{0};

        std::vector<Id> below(Id parent) {
            std::vector<Id> ids;
            const py::object nodes = (*ask_)(Nodes::all().find(parent));
            if (nodes.is_none()) return ids;
            for (const auto& child : nodes) {
                if (child.is_none()) continue;// that is what holds the outermost
                ids.push_back(idOf(py::reinterpret_borrow<py::object>(child)));
                seen_[ids.back()].in = parent;
            }
            return ids;
        }

        [[nodiscard]] bool late(const Seen& seen) const { return seen.round + 3 < round_; }

        // Whether it is in the tree, where nobody has asked for it lately: in a closed branch.
        bool isThere(Id id) {
            if (id == 0) return true;
            const auto it = seen_.find(id);
            if (it == seen_.end()) return false;
            Seen& seen = it->second;
            if (!late(seen)) return true;
            if (!seen.in) {
                seen.round = round_;
                return true;
            }
            const Id in = *seen.in;
            if (in == id) return false;// a ring
            seen.in = id;
            if (isThere(in)) below(in);
            return !late(seen);
        }

        // Lets go of what has not been in the tree for a while.
        void sweep() {
            ++round_;
            std::vector<Id> hidden;
            for (const auto& [id, seen] : seen_) {
                if (late(seen) && remembers(id)) hidden.push_back(id);
            }
            for (const Id id : hidden) isThere(id);
            for (auto it = seen_.begin(); it != seen_.end();) {
                if (!late(it->second)) {
                    ++it;
                    continue;
                }
                const auto object = Nodes::all().find(it->first);
                if (ids_.contains(object)) PyDict_DelItem(ids_.ptr(), object.ptr());
                Nodes::all().objects.erase(it->first);
                it = seen_.erase(it);
            }
        }
    };

    py::object dragValue(const ui::DragData& data) {
        if (const auto* object = std::any_cast<std::shared_ptr<py::object>>(&data.value)) return **object;
        if (const auto* id = std::any_cast<ui::Tree::Id>(&data.value)) return Nodes::all().find(*id);
        return py::none();
    }

    ui::DragData dragData(const std::string& kind, const py::object& value, const std::string& label) { return {kind, keep(value), label}; }

    // Anything with x, y and z: a Vector3, an Euler.
    struct Axes {
        std::shared_ptr<py::object> target, name;
        float scale;
        [[nodiscard]] py::object object() const { return name->is_none() ? *target : py::getattr(*target, *name); }
        [[nodiscard]] Vector3 read() const {
            Vector3 v;
            guarded("threepp.ui binding", [&] {
                const auto o = object();
                v.set(o.attr("x").cast<float>() * scale, o.attr("y").cast<float>() * scale, o.attr("z").cast<float>() * scale);
            });
            return v;
        }
        void write(const Vector3& v) const {
            guarded("threepp.ui binding", [&] {
                auto o = object();
                const auto put = [&](const char* axis, float value) {
                    if (o.attr(axis).cast<float>() * scale != value) o.attr(axis) = value / scale;
                };
                put("x", v.x);
                put("y", v.y);
                put("z", v.z);
            });
        }
    };

    int modsOf(bool shift, bool control, bool alt) {
        return (shift ? ui::InputEvent::Shift : 0) | (control ? ui::InputEvent::Control : 0) | (alt ? ui::InputEvent::Alt : 0);
    }

}// namespace

namespace threepp_py {

    void init_ui(py::module_& root) {

        using namespace ui;

        auto m = root.def_submodule("ui", "The native user interface: panels, controls and labels over the picture, styled with CSS.\n\n"
                                          "    ui = tp.ui.Document(canvas)\n"
                                          "    panel = ui.add(tp.ui.Panel('Vehicle'))\n"
                                          "    panel.slider('Speed', vehicle, 'speed', 0, 10)\n\n"
                                          "    def animate():\n"
                                          "        renderer.render(scene, camera)\n"
                                          "        ui.render(renderer)\n");

        // add() and the row methods hand out elements that their parent owns:
        // Element derives enable_shared_from_this, so the wrapper shares them.
        constexpr auto ref = py::return_value_policy::reference;

        // ---- Events ------------------------------------------------------------

        py::class_<PyEvent>(m, "Event", "What a handler given to Element.on gets.")
                .def_property_readonly("type", [](const PyEvent& e) {
                    for (const auto& [name, type] : eventTypes()) {
                        if (type == e.type) return name;
                    }
                    return std::string();
                })
                .def_property_readonly("target", [](const PyEvent& e) { return e.held; })
                .def_property_readonly("position", [](const PyEvent& e) { return Point(e.position.x, e.position.y); }, "Of the pointer, (x, y) in the document.")
                .def_property_readonly("delta", [](const PyEvent& e) { return Point(e.delta.x, e.delta.y); }, "pointermove: since the last one. wheel: notches.")
                .def_readonly("button", &InputEvent::button, "0 left, 1 right, 2 middle.")
                .def_property_readonly("key", [](const PyEvent& e) { return keyName(e.key); }, "As Canvas.on_key_pressed names it.")
                .def_property_readonly("character", [](const PyEvent& e) { return e.character ? std::u32string(1, e.character) : std::u32string(); }, "text: what was typed.")
                .def_property_readonly("shift", [](const PyEvent& e) { return (e.mods & InputEvent::Shift) != 0; })
                .def_property_readonly("control", [](const PyEvent& e) { return (e.mods & InputEvent::Control) != 0; })
                .def_property_readonly("alt", [](const PyEvent& e) { return (e.mods & InputEvent::Alt) != 0; })
                .def_readwrite("handled", &InputEvent::handled, "wheel, keydown: set it to keep the event from the scene.")
                .def("stop_propagation", &InputEvent::stopPropagation, "Keeps the event from the element's ancestors.");

        // ---- Element -----------------------------------------------------------

        py::class_<Element, std::shared_ptr<Element>>(m, "Element", "A box with a style, text or children, and handlers. `type` is what a stylesheet's type selector matches.")
                .def(py::init<std::string>(), py::arg("type") = "div")
                .def("add", [](Element& e, const std::shared_ptr<Element>& child) {
                         if (!child) throw py::type_error("add: an Element is wanted, not None");
                         e.append(child);
                         return child;
                     },
                     py::arg("child"), "Appends a child and returns it.")
                .def("insert", [](Element& e, size_t index, const std::shared_ptr<Element>& child) {
                         if (!child) throw py::type_error("insert: an Element is wanted, not None");
                         e.insert(index, child);
                     },
                     py::arg("index"), py::arg("child"))
                .def("remove", &Element::remove, "Takes the element out of its parent.")
                .def("clear", &Element::clear, "Removes all children: of a Panel, Section, Tabs, List or Dock what was put into it, of a TextArea the text.")
                .def_property_readonly("parent", &Element::parent, ref)
                .def_property_readonly("children", &Element::children)
                .def("find", [](const Element& e, const std::string& id) { return e.find(id); }, py::arg("id"), ref, "The first descendant with that id, or None.")
                .def_property_readonly("type", &Element::type)
                .def_property("id", &Element::id, [](Element& e, const std::string& id) { e.setId(id); })
                .def("add_class", [](Element& e, const std::string& names) -> Element& { return e.addClass(names); }, py::arg("names"), ref, "One class or several, separated by spaces. Returns self.")
                .def("remove_class", [](Element& e, const std::string& names) -> Element& { return e.removeClass(names); }, py::arg("names"), ref)
                .def("set_class", [](Element& e, const std::string& name, bool on) -> Element& { return e.setClass(name, on); }, py::arg("name"), py::arg("on"), ref)
                .def("has_class", [](const Element& e, const std::string& name) { return e.hasClass(name); }, py::arg("name"))
                .def("set_style", [](Element& e, const std::string& css) -> Element& { return e.setStyle(css); }, py::arg("css"), ref,
                     "Declarations of its own ('padding: 8px; width: 200px'), over every stylesheet. Those given before stay unless "
                     "named again; an empty value takes one away. Returns self.")
                .def_property("text", &Element::text, [](Element& e, const std::string& text) { e.setText(text); })
                .def_property("visible", &Element::visible, [](Element& e, bool v) { e.setVisible(v); })
                .def_property("disabled", &Element::disabled, [](Element& e, bool v) { e.setDisabled(v); }, "True for itself or an ancestor.")
                .def_property("tooltip", &Element::tooltip, [](Element& e, const std::string& text) { e.setTooltip(text); })
                .def_property("focusable", &Element::focusable, [](Element& e, bool v) { e.setFocusable(v); })
                .def("focus", &Element::focus)
                .def("blur", &Element::blur)
                .def("on", [](Element& e, const std::string& type, const py::function& f) {
                         return e.on(eventType(type), [f = keep(f)](InputEvent& event) {
                             guarded("threepp.ui handler", [&] {
                                 const py::object passed = py::cast(PyEvent(event));
                                 (*f)(passed);
                                 const auto& after = passed.cast<const PyEvent&>();
                                 event.stopped = after.stopped;
                                 event.handled = after.handled;
                             });
                         });
                     },
                     py::arg("type"), py::arg("handler"),
                     "Calls handler(event) on 'click', 'dblclick', 'pointerdown', 'pointerup', 'pointermove', 'pointerenter', "
                     "'pointerleave', 'wheel', 'keydown', 'keyup', 'text', 'focus', 'blur', 'change', 'editbegin' or 'editend', of this element and of those in it. "
                     "Returns an id for off().")
                .def("off", &Element::off, py::arg("id"))
                .def("on_click", [](Element& e, const py::function& f) -> Element& { return e.onClick(action(f)); }, py::arg("handler"), ref, "Calls handler() on a click. Returns self.")
                .def("on_edit", [](Element& e, const py::object& begin, const py::object& end) -> Element& { return e.onEdit(action(begin), action(end)); }, py::arg("begin"), py::arg("end"), ref,
                     "Calls begin() before the first and end() after the last change of an edit by the user, of this element or of any in it: "
                     "what an undo step is made of. A whole drag is one edit. Returns self.")
                .def("set_context_menu", [](Element& e, const py::object& fill) -> Element& { return e.setContextMenu(filler(fill)); }, py::arg("fill"), ref,
                     "fill(menu) is called each time the right mouse button opens it. Returns self.")
                .def("set_draggable", [](Element& e, const py::function& data) -> Element& {
                         return e.setDraggable([data = keep(data)]() -> std::optional<DragData> {
                             std::optional<DragData> out;
                             guarded("threepp.ui drag", [&] {
                                 const py::object said = (*data)();
                                 if (said.is_none()) return;
                                 const auto parts = said.cast<py::tuple>();
                                 if (parts.size() < 2) throw py::value_error("set_draggable: data() returns (kind, value) or (kind, value, label)");
                                 out = dragData(parts[0].cast<std::string>(), parts[1], parts.size() > 2 ? parts[2].cast<std::string>() : "");
                             });
                             return out;
                         });
                     },
                     py::arg("data"), ref, "data() returns what is dragged, (kind, value, label), or None for nothing now. Returns self.")
                .def("on_drop", [](Element& e, const std::string& kind, const py::function& handler, const py::object& accepts) -> Element& {
                         std::function<bool(const DragData&)> may;
                         if (!accepts.is_none()) may = [f = keep(accepts)](const DragData& d) {
                             bool yes = false;
                             guarded("threepp.ui drag", [&] { yes = py::bool_((*f)(dragValue(d))); });
                             return yes;
                         };
                         return e.onDrop(kind, [f = keep(handler)](const DragData& d) { guarded("threepp.ui drag", [&] { (*f)(dragValue(d)); }); }, std::move(may));
                     },
                     py::arg("kind"), py::arg("handler"), py::arg("accepts") = py::none(), ref,
                     "Calls handler(value) with what is dropped on it, if it is of that kind and accepts(value). Returns self.")
                .def_property_readonly("bounds", [](const Element& e) { return box(e.bounds()); }, "(x, y, width, height) in the document, as of the last frame.")
                .def_property_readonly("hovered", [](const Element& e) { return e.is(Element::Hover); })
                .def_property_readonly("focused", [](const Element& e) { return e.is(Element::Focused); })
                .def("scroll_to", &Element::scrollTo, py::arg("offset"), py::arg("smooth") = false)
                .def("scroll_into_view", &Element::scrollIntoView)
                .def("mark_for_paint", &Element::markForPaint, "Draws the element again: for a Drawing whose content has changed.");

        // ---- Widgets -----------------------------------------------------------

        py::class_<Label, Element, std::shared_ptr<Label>>(m, "Label", "Text. Given a function, it shows what that returns, every frame.")
                .def(py::init([](const py::object& text) {
                         if (py::isinstance<py::str>(text)) return std::make_shared<Label>(text.cast<std::string>());
                         if (!PyCallable_Check(text.ptr())) return std::make_shared<Label>(py::str(text).cast<std::string>());
                         const auto last = std::make_shared<std::string>();
                         return std::make_shared<Label>([f = keep(text), last] {
                             guarded("threepp.ui label", [&] { *last = py::str((*f)()).cast<std::string>(); });
                             return *last;
                         });
                     }),
                     py::arg("text") = py::str(""));

        py::class_<Button, Element, std::shared_ptr<Button>>(m, "Button")
                .def(py::init([](const std::string& text, const py::object& on_click) { return std::make_shared<Button>(text, action(on_click)); }),
                     py::arg("text") = "", py::arg("on_click") = py::none());

        py::class_<Checkbox, Element, std::shared_ptr<Checkbox>>(m, "Checkbox")
                .def(py::init<std::string, bool>(), py::arg("text") = "", py::arg("value") = false)
                .def_property("value", &Checkbox::value, &Checkbox::setValue)
                .def("on_change", [](Checkbox& c, const py::function& f) -> Checkbox& { return c.onChange(listener<bool>(f)); }, py::arg("handler"), ref, "Calls handler(value) when the user changes it. Returns self.");

        py::class_<Switch, Checkbox, std::shared_ptr<Switch>>(m, "Switch", "A Checkbox that looks like a sliding switch.")
                .def(py::init<std::string, bool>(), py::arg("text") = "", py::arg("value") = false);

        py::class_<Slider, Element, std::shared_ptr<Slider>>(m, "Slider")
                .def(py::init<float, float, float, float>(), py::arg("min"), py::arg("max"), py::arg("value"), py::arg("step") = 0.f)
                .def_property("value", &Slider::value, &Slider::setValue)
                .def_property_readonly("min", &Slider::min)
                .def_property_readonly("max", &Slider::max)
                .def("set_range", &Slider::setRange, py::arg("min"), py::arg("max"), py::arg("step") = 0.f)
                .def("set_format", [](Slider& s, const py::object& format) -> Slider& { setFormat(s, format); return s; }, py::arg("format"), ref,
                     "How the number beside it reads: '%.1f m/s', or format(value) -> str, which may give a word. Returns self.")
                .def("on_change", [](Slider& s, const py::function& f) -> Slider& { return s.onChange(listener<float>(f)); }, py::arg("handler"), ref, "Calls handler(value) when the user changes it. Returns self.");

        py::class_<TextInput, Element, std::shared_ptr<TextInput>>(m, "TextInput", "What a TextField and a TextArea have in common.")
                .def("select_all", &TextInput::selectAll)
                .def_property_readonly("selected_text", &TextInput::selectedText)
                .def("insert_text", &TextInput::insert, py::arg("text"), "In place of the selection, as if it had been typed.")
                .def("undo", &TextInput::undo, "Returns whether there was something.")
                .def("redo", &TextInput::redo)
                .def("set_read_only", &TextInput::setReadOnly, py::arg("read_only") = true);

        py::class_<TextArea, TextInput, std::shared_ptr<TextArea>>(m, "TextArea", "Text of many lines to type in; its text is `text`.")
                .def(py::init([](const std::string& text, const std::string& placeholder, bool code) {
                         auto area = std::make_shared<TextArea>(text, placeholder);
                         area->setCode(code);
                         return area;
                     }),
                     py::arg("text") = "", py::arg("placeholder") = "", py::arg("code") = false,
                     "code: a font of one width, numbered lines that are not broken, and Tab to indent.")
                .def("on_change", [](TextArea& t, const py::function& f) -> TextArea& { return t.onChange(listener<const std::string&>(f)); }, py::arg("handler"), ref, "Calls handler(text) at every edit. Returns self.")
                .def_property_readonly("line", &TextArea::line, "Where the caret is, from 0.")
                .def_property_readonly("column", &TextArea::column)
                .def("go_to_line", &TextArea::goToLine, py::arg("line"))
                .def("set_marked_line", &TextArea::setMarkedLine, py::arg("line"), "Where an error is, say; below 0: none.");

        py::class_<TextField, TextInput, std::shared_ptr<TextField>>(m, "TextField", "One line to type in; its text is `text`.")
                .def(py::init<std::string, std::string>(), py::arg("text") = "", py::arg("placeholder") = "")
                .def("on_change", [](TextField& t, const py::function& f) -> TextField& { return t.onChange(listener<const std::string&>(f)); }, py::arg("handler"), ref, "Calls handler(text) at every edit. Returns self.")
                .def("on_submit", [](TextField& t, const py::function& f) -> TextField& { return t.onSubmit(listener<const std::string&>(f)); }, py::arg("handler"), ref, "Calls handler(text) at Enter. Returns self.");

        py::class_<NumberField, TextField, std::shared_ptr<NumberField>>(m, "NumberField")
                .def(py::init<double, double, int>(), py::arg("value") = 0.0, py::arg("step") = 1.0, py::arg("decimals") = -1)
                .def_property("value", &NumberField::value, &NumberField::setValue)
                .def("set_range", &NumberField::setRange, py::arg("min"), py::arg("max"))
                .def("set_format", [](NumberField& n, const py::object& format) -> NumberField& { setFormat(n, format); return n; }, py::arg("format"), ref,
                     "How it reads while it is not typed in: '%.1f m/s', or format(value) -> str, which may give a word. Returns self.")
                .def("on_change", [](NumberField& n, const py::function& f) -> NumberField& { return n.onChange(listener<double>(f)); }, py::arg("handler"), ref, "Calls handler(value) when the user changes it. Returns self.");

        py::class_<VectorField, Element, std::shared_ptr<VectorField>>(m, "VectorField", "Three numbers next to each other.")
                .def(py::init<const Vector3&, double>(), py::arg("value") = Vector3(), py::arg("step") = 0.1)
                .def_property("value", &VectorField::value, &VectorField::setValue)
                .def("field", &VectorField::field, py::arg("axis"), ref, "The NumberField of an axis, 0 to 2.")
                .def("on_change", [](VectorField& v, const py::function& f) -> VectorField& { return v.onChange(listener<const Vector3&>(f)); }, py::arg("handler"), ref);

        py::class_<Select, Element, std::shared_ptr<Select>>(m, "Select")
                .def(py::init<std::vector<std::string>, int>(), py::arg("options"), py::arg("index") = 0)
                .def_property("index", &Select::index, &Select::setIndex)
                .def_property("options", &Select::options, &Select::setOptions)
                .def("on_change", [](Select& s, const py::function& f) -> Select& { return s.onChange(listener<int>(f)); }, py::arg("handler"), ref, "Calls handler(index) when the user chooses. Returns self.");

        py::class_<ColorField, Element, std::shared_ptr<ColorField>>(m, "ColorField")
                .def(py::init([](const Color& c) { return std::make_shared<ColorField>(c); }), py::arg_v("color", Color(0xffffff), "0xffffff"))
                .def_property("value", &ColorField::value, &ColorField::setValue)
                .def("on_change", [](ColorField& c, const py::function& f) -> ColorField& { return c.onChange(listener<const Color&>(f)); }, py::arg("handler"), ref, "Calls handler(color) when the user changes it. Returns self.");

        py::class_<Progress, Element, std::shared_ptr<Progress>>(m, "Progress", "How far along, 0 to 1.")
                .def(py::init([](float value, const std::string& text) {
                         auto p = std::make_shared<Progress>(value);
                         if (!text.empty()) p->setText(text);
                         return p;
                     }),
                     py::arg("value") = 0.f, py::arg("text") = "", "text: words on the bar, which is then tall enough for them: '+3.2 V'.")
                .def_property("value", &Progress::value, &Progress::setValue)
                .def("bind", [](Progress& p, const py::function& f) -> Progress& { return p.bind([f = keep(f)] { float v = 0.f; guarded("threepp.ui progress", [&] { v = (*f)().cast<float>(); }); return v; }); },
                     py::arg("value"), ref, "Asks value() for how far along every frame. Returns self.")
                .def("bind_text", [](Progress& p, const py::function& f) -> Progress& { return p.bindText([f = keep(f)] { std::string t; guarded("threepp.ui progress", [&] { t = py::str((*f)()).cast<std::string>(); }); return t; }); },
                     py::arg("text"), ref, "Asks text() for the words on the bar every frame. Returns self.");

        py::class_<Svg, std::shared_ptr<Svg>>(m, "Svg",
                                              "An SVG picture for an interface: an icon, a logo, a diagram. Drawn at the size it is shown. What the file "
                                              "gives no colour, and what it gives currentColor, has the colour of the text.")
                .def_static("load", &Svg::load, py::arg("path"), "None, and a line in the log, if it cannot be read.")
                .def_static("parse", &Svg::parse, py::arg("text"), "From '<svg ...>...</svg>'.")
                .def_property_readonly("width", &Svg::width)
                .def_property_readonly("height", &Svg::height)
                .def_property_readonly("in_text_color", &Svg::inTextColor, "Nothing in it has a colour of its own.")
                .def("texture", [](const Svg& s, int width, int height, const py::object& text) { return s.texture(width, height, color(text)); },
                     py::arg("width"), py::arg("height"), py::arg("color") = "white", "The picture that many pixels large, also for a material.");

        py::class_<ImageView, Element, std::shared_ptr<ImageView>>(m, "ImageView", "A texture or an Svg, at its own size unless the style gives it another.")
                .def(py::init([](const std::shared_ptr<Texture>& t) { return std::make_shared<ImageView>(t); }), py::arg("texture") = py::none())
                .def(py::init([](const std::shared_ptr<Svg>& s) { return std::make_shared<ImageView>(s); }), py::arg("svg").none(false))
                .def("set_texture", &ImageView::setTexture, py::arg("texture"))
                .def("set_svg", &ImageView::setSvg, py::arg("svg"));

        py::class_<ui::Plot, Element, std::shared_ptr<ui::Plot>>(
                m, "Plot",
                "threepp.Plot as part of an interface: axes, ticks, a legend and any number of series, laid out "
                "for whatever size the element gets, in the colours and the font of its style.")
                .def(py::init(&plot), py::arg("title") = "", py::arg("x_label") = "", py::arg("y_label") = "", py::arg("window") = 0.0,
                     py::arg("legend_values") = false, py::arg("x_tick_labels") = true, py::arg("line_width") = 2.f, kPlotDoc)
                .def(py::init<std::shared_ptr<threepp::Plot>>(), py::arg("plot").none(false), "Shows a threepp.Plot there is already, one in a PlotOverlay say, here as well.")
                .def("add_series", &ui::Plot::addSeries, py::arg("name") = "", py::arg("color") = py::none(), "A new line, to add(x, y) to.")
                .def_property_readonly("plot", &ui::Plot::plot, "The threepp.Plot, for its limits and the rest.");

        py::class_<Sparkline, Element, std::shared_ptr<Sparkline>>(m, "Sparkline", "The last values of a signal as a bare line: its shape, where there is no room for a Plot.")
                .def(py::init<size_t>(), py::arg("capacity") = 120)
                .def("push", &Sparkline::push, py::arg("value"))
                .def("set_values", &Sparkline::setValues, py::arg("values"))
                .def("set_range", &Sparkline::setRange, py::arg("min"), py::arg("max"), "Without one it fits itself to its values.");

        py::class_<List, Element, std::shared_ptr<List>>(m, "List", "Rows by the thousand, of which only those that are seen exist.")
                .def(py::init([](size_t count, const py::function& fill) {
                         return std::make_shared<List>(count, [f = keep(fill)](size_t index, Element& row) {
                             guarded("threepp.ui list", [&] { (*f)(index, row.shared_from_this()); });
                         });
                     }),
                     py::arg("count"), py::arg("fill"), "fill(index, row) puts a row's content into an Element.")
                .def_property("count", &List::count, &List::setCount)
                .def_property("row_height", &List::rowHeight, &List::setRowHeight)
                .def("set_following", &List::setFollowing, py::arg("following") = true, "Stays at the end as rows are added, until the user scrolls away from it.")
                .def("refresh", &List::refresh, "Fills the rows that are seen anew.")
                .def("scroll_to_row", &List::scrollToRow, py::arg("index"))
                .def("row", &List::row, py::arg("index"), ref, "The element of a row, or None if it is not one that is seen.");

        py::class_<PyTable, Element, std::shared_ptr<PyTable>>(
                m, "Table",
                "Things in rows, with a column for each of what there is to say about them. rows is a list, or any sequence, of objects or "
                "dicts; it may change, and is looked at every frame, for what is seen. range(n) is for rows that are only a number. A press on "
                "the name of a column sorts by it, the border behind the name makes it wider, and Control+C copies the rows that are selected.")
                .def(py::init<const py::object&>(), py::arg("rows"))
                .def_property("rows", &PyTable::rows, &PyTable::setRows)
                .def("add_column", [](PyTable& t, const std::string& name, const py::object& value, const std::optional<float>& width, int decimals, const std::optional<std::string>& align,
                                      float grow, bool sortable, const py::object& class_name, const py::object& content, const std::string& tooltip) -> PyTable& {
                         std::optional<TextAlign> at;
                         if (align) {
                             if (*align == "left") at = TextAlign::Left;
                             else if (*align == "center") at = TextAlign::Center;
                             else if (*align == "right") at = TextAlign::Right;
                             else throw py::value_error("a column is aligned 'left', 'center' or 'right', not '" + *align + "'");
                         }
                         auto& column = t.add(name, value, decimals);
                         if (width) column.setWidth(*width);
                         if (at) column.setAlign(*at);
                         if (grow > 0.f) column.setGrow(grow);
                         if (!class_name.is_none()) column.setClass(t.of<std::string>(class_name, ""));
                         if (!content.is_none()) column.setContent([&t, f = keep(content)](size_t row, Element& cell) {
                             guarded("threepp.ui table", [&] { (*f)(t.item(row), cell.shared_from_this()); });
                         });
                         column.setSortable(sortable).setTooltip(tooltip);
                         return t;
                     },
                     py::arg("name"), py::arg("value"), py::kw_only(), py::arg("width") = py::none(), py::arg("decimals") = -1, py::arg("align") = py::none(), py::arg("grow") = 0.f,
                     py::arg("sortable") = true, py::arg("class_name") = py::none(), py::arg("content") = py::none(), py::arg("tooltip") = "", ref,
                     "value is the name of an attribute (or a key) of the rows, or a function of a row; what it gives may be a number, shown with that many "
                     "decimals, or a text. class_name(row) gives classes for the stylesheet, and content(row, cell) puts something else than the text into "
                     "the cell. The room that is left goes to the columns that grow, or to the first one of text. Returns self.")
                .def("clear_columns", &PyTable::clearColumns)
                .def("column_width", [](PyTable& t, const py::object& column) { return t.column(t.indexOf(column)).width(); }, py::arg("column"), "Of a column by its name or number.")
                .def("set_column_width", [](PyTable& t, const py::object& column, float width) { t.column(t.indexOf(column)).setWidth(width); }, py::arg("column"), py::arg("width"))
                .def("sort_by", [](PyTable& t, const py::object& column, bool descending) { t.sortBy(t.indexOf(column), descending); }, py::arg("column"), py::arg("descending") = false,
                     "By a column, its name or number.")
                .def("unsort", &PyTable::unsort, "In the order of the rows again.")
                .def_property_readonly("sorted_by", [](PyTable& t) { return t.sortedBy() ? std::optional(t.column(*t.sortedBy()).name()) : std::nullopt; }, "The name of a column, or None.")
                .def_property_readonly("descending", &PyTable::descending)
                .def("set_filter", [](PyTable& t, const py::object& f) { t.setFilter(t.of<bool>(f, true)); }, py::arg("filter"),
                     "Shows only the rows for which filter(row) is true; None: all. Asked again at refresh().")
                .def("refresh", &PyTable::refresh, "Sorts, filters and fills anew: what the order hangs on has changed.")
                .def("set_live", &PyTable::setLive, py::arg("live"), "False: asks only after refresh(), and not every frame.")
                .def("set_row_class", [](PyTable& t, const py::object& f) { t.setRowClass(t.of<std::string>(f, "")); }, py::arg("class_name"), "class_name(row) gives classes for the stylesheet.")
                .def("set_multiple", &PyTable::setMultiple, py::arg("multiple") = true, "Several rows can be selected, with Control and Shift.")
                .def_property("selected", [](const PyTable& t) { return t.item(t.selected()); }, [](PyTable& t, const py::object& row) {
                         if (row.is_none()) return t.setSelected(std::nullopt);
                         t.setSelected(t.rows().attr("index")(row).cast<size_t>());
                     }, "The row chosen last, or None. It is kept by its place in the rows: after one is put in or taken out before it, "
                        "set it again.")
                .def_property("selected_index", &PyTable::selected, &PyTable::setSelected)
                .def_property_readonly("selection", [](const PyTable& t) { return t.items(t.selection()); })
                .def_property_readonly("selected_text", &PyTable::selectedText, "What Control+C copies: a line for each row, with a tab between the columns.")
                .def("on_select", [](PyTable& t, const py::function& f) -> PyTable& {
                         t.onSelect([&t, f = keep(f)](size_t row) { guarded("threepp.ui table", [&] { (*f)(t.item(row)); }); });
                         return t;
                     }, py::arg("handler"), ref, "Calls handler(row) when the user selects one. Returns self.")
                .def("on_selection", [](PyTable& t, const py::function& f) -> PyTable& {
                         t.onSelection([&t, f = keep(f)](const std::vector<size_t>& rows) { guarded("threepp.ui table", [&] { (*f)(t.items(rows)); }); });
                         return t;
                     }, py::arg("handler"), ref, "Calls handler(rows) with all that are selected. Returns self.")
                .def("on_activate", [](PyTable& t, const py::function& f) -> PyTable& {
                         t.onActivate([&t, f = keep(f)](size_t row) { guarded("threepp.ui table", [&] { (*f)(t.item(row)); }); });
                         return t;
                     }, py::arg("handler"), ref, "A double click or Enter. Returns self.")
                .def("set_menu", [](PyTable& t, const py::function& f) -> PyTable& {
                         t.setMenu([&t, f = keep(f)](std::optional<size_t> row, Menu& menu) { guarded("threepp.ui menu", [&] { (*f)(t.item(row), py::cast(&menu, py::return_value_policy::reference)); }); });
                         return t;
                     }, py::arg("fill"), ref, "fill(row, menu) for the right mouse button; row is None for the space under the rows. Returns self.")
                .def("scroll_to_row", &PyTable::scrollToRow, py::arg("index"))
                .def("row", [](const PyTable& t, size_t index) { return t.row(index); }, py::arg("index"), ref, "The element of a row, or None if it is not one that is seen.")
                .def_property_readonly("count", [](const PyTable& t) { return t.count(); })
                .def_property_readonly("shown_count", [](const PyTable& t) { return t.shownCount(); }, "Those that the filter lets through.");

        py::class_<PyTree, Element, std::shared_ptr<PyTree>>(
                m, "Tree",
                "Things in things. children(node) gives what is in a node, and for None the outermost ones; a node is any object that "
                "can be a key of a dict. row(node) gives its name, or a dict with text, icon (an Svg), note, tooltip, class_name and selected. "
                "It asks every frame, for what is open.")
                .def(py::init<const py::function&, const py::object&>(), py::arg("children"), py::arg("row") = py::none())
                .def_property("selected", [](const PyTree& t) { return Nodes::all().find(t.selected()); }, [](PyTree& t, const py::object& node) { t.setSelected(t.idOf(node)); })
                .def("on_select", [](PyTree& t, const py::function& f) -> PyTree& {
                         t.onSelect([f = keep(f)](Tree::Id id) { guarded("threepp.ui tree", [&] { (*f)(Nodes::all().find(id)); }); });
                         return t;
                     }, py::arg("handler"), ref, "Calls handler(node) when the user selects one. Returns self.")
                .def("on_activate", [](PyTree& t, const py::function& f) -> PyTree& {
                         t.onActivate([f = keep(f)](Tree::Id id) { guarded("threepp.ui tree", [&] { (*f)(Nodes::all().find(id)); }); });
                         return t;
                     }, py::arg("handler"), ref, "A double click or Enter. Returns self.")
                .def("on_rename", [](PyTree& t, const py::function& f) -> PyTree& {
                         t.onRename([f = keep(f)](Tree::Id id, const std::string& name) { guarded("threepp.ui tree", [&] { (*f)(Nodes::all().find(id), name); }); });
                         return t;
                     }, py::arg("handler"), ref, "Lets a name be typed in its place, with F2 or rename(); calls handler(node, name). Returns self.")
                .def("rename", [](PyTree& t, const py::object& node) { t.rename(t.idOf(node)); }, py::arg("node"))
                .def("set_menu", [](PyTree& t, const py::function& f) -> PyTree& {
                         t.setMenu([f = keep(f)](Tree::Id id, Menu& menu) { guarded("threepp.ui menu", [&] { (*f)(Nodes::all().find(id), py::cast(&menu, py::return_value_policy::reference)); }); });
                         return t;
                     }, py::arg("fill"), ref, "fill(node, menu) for the right mouse button; node is None for the space under the rows. Returns self.")
                .def("set_movable", [](PyTree& t, const py::function& move, const py::object& accepts, const std::string& kind) -> PyTree& {
                         std::function<bool(Tree::Id, Tree::Id)> may;
                         if (!accepts.is_none()) may = [f = keep(accepts)](Tree::Id what, Tree::Id onto) {
                             bool yes = false;
                             guarded("threepp.ui tree", [&] { yes = py::bool_((*f)(Nodes::all().find(what), Nodes::all().find(onto))); });
                             return yes;
                         };
                         t.setMovable([f = keep(move)](Tree::Id what, Tree::Id onto) { guarded("threepp.ui tree", [&] { (*f)(Nodes::all().find(what), Nodes::all().find(onto)); }); }, std::move(may), kind);
                         return t;
                     }, py::arg("move"), py::arg("accepts") = py::none(), py::arg("kind") = "node", ref,
                     "Nodes can be dragged into each other: calls move(node, onto), onto None for the outside, if accepts(node, onto). "
                     "Elsewhere they can be dropped as `kind`. Returns self.")
                .def("is_open", [](PyTree& t, const py::object& node) { return t.isOpen(t.idOf(node)); }, py::arg("node"))
                .def("set_open", [](PyTree& t, const py::object& node, bool open) { t.setOpen(t.idOf(node), open); }, py::arg("node"), py::arg("open") = true)
                .def("set_open_levels", &Tree::setOpenLevels, py::arg("levels"), "How many levels are open from the start.")
                .def("reveal", [](PyTree& t, const py::object& node) { return t.reveal(t.idOf(node)); }, py::arg("node"), "Opens what it is in and scrolls to it.")
                .def("set_live", &Tree::setLive, py::arg("live"), "False: asks only after refresh().")
                .def("refresh", &Tree::refresh)
                .def_property_readonly("under_pointer", [](const PyTree& t) { return Nodes::all().find(t.underPointer()); })
                .def_property_readonly("count", [](const PyTree& t) { return t.count(); }, "Rows, seen or not.")
                .def("row", [](const PyTree& t, size_t index) { return t.row(index); }, py::arg("index"), ref);

        py::class_<MenuItem, Element, std::shared_ptr<MenuItem>>(m, "MenuItem")
                .def("set_ticked", &MenuItem::setTicked, py::arg("ticked") = true, ref)
                .def("set_icon", &MenuItem::setIcon, py::arg("icon"), ref);

        py::class_<Menu, Element, std::shared_ptr<Menu>>(m, "Menu", "Filled by a function each time it opens.")
                .def("item", [](Menu& menu, const std::string& text, const py::object& on_click, const std::string& shortcut, const std::shared_ptr<Svg>& icon, bool disabled) -> MenuItem& {
                         auto& item = menu.item(text, action(on_click), shortcut);
                         if (icon) item.setIcon(icon);
                         item.setDisabled(disabled);
                         return item;
                     },
                     py::arg("text"), py::arg("on_click") = py::none(), py::arg("shortcut") = "", py::arg("icon") = py::none(), py::arg("disabled") = false, ref,
                     "The shortcut is only shown.")
                .def("check", [](Menu& menu, const std::string& text, const py::object& target, const py::object& attribute, const py::object& on_change, const std::string& shortcut) -> MenuItem& {
                         const Target<bool> t({"check", text, "check('Lights', car, 'lights')", "check('Lights', True, on_change=heard)"}, target, attribute);
                         return menu.check(text, t.value, [binding = t.binding, heard = listener<bool>(on_change)](bool on) {
                             if (binding) binding->write(on);
                             if (heard) heard(on);
                         }, shortcut);
                     },
                     py::arg("text"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("on_change") = py::none(), py::arg("shortcut") = "", ref,
                     (std::string("With a tick, turned on and off by a click.") + kBoundDoc).c_str())
                .def("submenu", [](Menu& menu, const std::string& text, const py::function& fill) -> MenuItem& { return menu.submenu(text, filler(fill)); }, py::arg("text"), py::arg("fill"), ref)
                .def("separator", &Menu::separator);

        py::class_<MenuBar, Element, std::shared_ptr<MenuBar>>(m, "MenuBar", "The menus at the top of a window. Whatever else is added stands after them.")
                .def(py::init<>())
                .def("menu", [](MenuBar& bar, const std::string& title, const py::function& fill) -> Element& { return bar.menu(title, filler(fill)); }, py::arg("title"), py::arg("fill"), ref,
                     "fill(menu) is called each time it opens.");

        py::class_<PyPainter>(m, "Painter", "Draws in a Drawing. Lengths are UI units, colours '#rrggbb', 'rgba(..)', 0xrrggbb or (r, g, b[, a]).")
                .def("fill", [](const PyPainter& p, const std::tuple<float, float, float, float>& r, const py::object& c, float radius) { p.get().fill(rect(r), color(c), radius); },
                     py::arg("rect"), py::arg("color"), py::arg("radius") = 0.f, "A box (x, y, width, height).")
                .def("line", [](const PyPainter& p, const Point& a, const Point& b, float w, const py::object& c) { p.get().line(vec(a), vec(b), w, color(c)); },
                     py::arg("start"), py::arg("end"), py::arg("thickness"), py::arg("color"))
                .def("polyline", [](const PyPainter& p, const std::vector<Point>& points, float w, const py::object& c) { p.get().polyline(vecs(points), w, color(c)); },
                     py::arg("points"), py::arg("thickness"), py::arg("color"))
                .def("triangle", [](const PyPainter& p, const Point& a, const Point& b, const Point& c, const py::object& fill) { p.get().triangle(vec(a), vec(b), vec(c), color(fill)); },
                     py::arg("a"), py::arg("b"), py::arg("c"), py::arg("color"))
                .def("arc", [](const PyPainter& p, const Point& centre, float r, float w, float from, float to, const py::object& c) { p.get().arc(vec(centre), r, w, from, to, color(c)); },
                     py::arg("center"), py::arg("radius"), py::arg("thickness"), py::arg("start"), py::arg("end"), py::arg("color"), "Angles in radians, clockwise from the right.")
                .def("text", [](const PyPainter& p, const std::string& text, const Point& at, float size, const py::object& c, bool bold) {
                         return p.get().text(text, at.first, at.second, bold ? *FontFace::defaultBold() : *FontFace::defaultRegular(), size, color(c));
                     },
                     py::arg("text"), py::arg("baseline"), py::arg("size"), py::arg("color"), py::arg("bold") = false,
                     "From the start of its baseline. Returns the x where it ends.")
                .def_static("text_width", [](const std::string& text, float size, bool bold) { return (bold ? *FontFace::defaultBold() : *FontFace::defaultRegular()).width(text, size); },
                            py::arg("text"), py::arg("size"), py::arg("bold") = false);

        py::class_<Drawing, Element, std::shared_ptr<Drawing>>(m, "Drawing", "Whatever draw(painter, rect) draws: gauges, maps, crosshairs. mark_for_paint() draws it again.")
                .def(py::init([](const py::function& draw) {
                         return std::make_shared<Drawing>([f = keep(draw)](Painter& painter, const Rect& r) {
                             guarded("threepp.ui drawing", [&] {
                                 const auto p = std::make_shared<PyPainter>(PyPainter{&painter});
                                 const py::object passed = py::cast(p.get(), py::return_value_policy::copy);
                                 try {
                                     (*f)(passed, box(r));
                                 } catch (...) {
                                     passed.cast<PyPainter&>().painter = nullptr;
                                     throw;
                                 }
                                 passed.cast<PyPainter&>().painter = nullptr;
                             });
                         });
                     }),
                     py::arg("draw"));

        // ---- Rows --------------------------------------------------------------

        py::class_<Fields, Element, std::shared_ptr<Fields>> fields(m, "Fields", "Adds whole rows: a name on the left, a control on the right.");
        py::class_<Section, Fields, std::shared_ptr<Section>> section(m, "Section", "Rows under a heading that folds them away.");
        fields
                .def(py::init<std::string>(), py::arg("type") = "fields")
                .def_property_readonly("body", [](Fields& f) -> Element& { return f.body(); }, ref, "Where the rows go.")
                .def("row", [](Fields& f, const std::string& name, const std::shared_ptr<Element>& control) {
                         if (!control) throw py::type_error("row: an Element is wanted, not None");
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("control"), "A row with a control of your own, which it returns.")
                .def("slider", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, float min, float max, float step, const py::object& on_change, bool logarithmic,
                                  const py::object& format) {
                         const Call call{"slider", name, "slider('Speed', car, 'speed', 0, 10)", "slider('Speed', 4.2, min=0, max=10)"};
                         const Target<float> t(call, target, attribute);
                         auto control = std::make_shared<Slider>(min, max, t.value, step);
                         // A variable keeps its value, and the slider shows it. A value alone goes into the range.
                         if (!t.binding && control->value() != t.value) {
                             THREEPP_LOG(kLog, Warn) << call.name() << ": " << shown(python(t.value)) << " is outside its range, " << shown(python(min))
                                                     << " to " << shown(python(max)) << ", and becomes " << shown(python(control->value()));
                         }
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<float>(on_change)) control->onChange(std::move(l));
                         control->setLogarithmic(logarithmic);
                         f.row(name, control);
                         setFormat(*control, format);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("min") = 0.f, py::arg("max") = 1.f, py::arg("step") = 0.f, py::arg("on_change") = py::none(),
                     py::arg("logarithmic") = false, py::arg("format") = py::none(),
                     (std::string("A slider with its number next to it. logarithmic: equal steps are equal factors, for what spans orders of magnitude. "
                                  "format: how the number reads, '%.1f m/s', or format(value) -> str.") + kBoundDoc).c_str())
                .def("number", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, double step, const py::object& on_change, const py::object& format) {
                         const Target<double> t({"number", name, "number('Gain', car, 'gain')", "number('Gain', 1.5, step=0.1)"}, target, attribute);
                         auto control = std::make_shared<NumberField>(t.value, step);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<double>(on_change)) control->onChange(std::move(l));
                         setFormat(*control, format);
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("step") = 0.1, py::arg("on_change") = py::none(), py::arg("format") = py::none(),
                     (std::string("A number to type in. format: how it reads, '%.1f m/s', or format(value) -> str.") + kBoundDoc).c_str())
                .def("vector", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, double step, bool degrees, const py::object& on_change) {
                         if (!attribute.is_none() && !py::isinstance<py::str>(attribute)) {
                             Call{"vector", name, "vector('Position', mesh, 'position')", "vector('Position', mesh.position, step=0.1)"}.refuse(target, attribute);
                         }
                         const Axes axes{keep(target), keep(attribute), degrees ? math::RAD2DEG : 1.f};
                         auto control = std::make_shared<VectorField>(axes.read(), step);
                         control->bind({[axes] { return axes.read(); }, [axes](const Vector3& v) { axes.write(v); }});
                         if (auto l = listener<const Vector3&>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("step") = 0.1, py::arg("degrees") = false, py::arg("on_change") = py::none(),
                     "X, Y and Z of something that has them, written in place: vector('Position', mesh, 'position'), or with degrees vector('Rotation', mesh, 'rotation', degrees=True).")
                .def("checkbox", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<bool> t({"checkbox", name, "checkbox('Lights', car, 'lights')", "checkbox('Lights', True, on_change=heard)"}, target, attribute);
                         auto control = std::make_shared<Checkbox>("", t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<bool>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target") = false, py::arg("attribute") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("On or off.") + kBoundDoc).c_str())
                .def("select", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, std::optional<std::vector<std::string>> options, const py::object& on_change) {
                         constexpr const char* bound = "select('Mode', car, 'mode', ['Idle', 'Drive'])";
                         const Target<int> t({"select", name, bound, "select('Mode', 0, options=['Idle', 'Drive'])"}, target, attribute);
                         if (!options) throw py::type_error("select '" + name + "' was given no options, as in " + bound);
                         auto control = std::make_shared<Select>(std::move(*options), t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<int>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("options") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("One of `options`, by its index.") + kBoundDoc).c_str())
                .def("text_field", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<std::string> t({"text_field", name, "text_field('Name', car, 'name')", "text_field('Name', 'Otter', on_change=heard)"}, target, attribute);
                         auto control = std::make_shared<TextField>(t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<const std::string&>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target") = py::str(""), py::arg("attribute") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("Text to type in.") + kBoundDoc).c_str())
                .def("color", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<Color> t({"color", name, "color('Paint', material, 'color')", "color('Paint', tp.Color('red'), on_change=heard)"}, target, attribute);
                         auto control = std::make_shared<ColorField>(t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<const Color&>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("A colour with a picker, e.g. color('Paint', material, 'color').") + kBoundDoc).c_str())
                .def("button", [](Fields& f, const std::string& name, const py::object& on_click) -> Button& { return f.button(name, action(on_click)); },
                     py::arg("name"), py::arg("on_click") = py::none(), ref)
                .def("value", [](Fields& f, const std::string& name, const py::function& text) {
                         const auto control = py::type::of<Label>()(text).cast<std::shared_ptr<Label>>();
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("text"), "A readout: shows what text() returns, every frame.")
                .def("plot", [](Fields& f, const std::string& title, const std::string& xLabel, const std::string& yLabel, double window, bool legendValues, bool xTickLabels, float lineWidth) {
                         const auto p = plot(title, xLabel, yLabel, window, legendValues, xTickLabels, lineWidth);
                         f.body().append(p);
                         return p;
                     },
                     py::arg("title") = "", py::arg("x_label") = "", py::arg("y_label") = "", py::arg("window") = 0.0,
                     py::arg("legend_values") = false, py::arg("x_tick_labels") = true, py::arg("line_width") = 2.f, kPlotDoc)
                .def("sparkline", [](Fields& f, const std::string& name, size_t capacity) -> Sparkline& { return f.sparkline(name, capacity); }, py::arg("name") = "", py::arg("capacity") = 120, ref)
                .def("label", [](Fields& f, const std::string& text) -> Label& { return f.label(text); }, py::arg("text"), ref)
                .def("separator", [](Fields& f) -> Element& { return f.separator(); }, ref)
                .def("section", [](Fields& f, const std::string& title, bool open) -> Section& { return f.section(title, open); }, py::arg("title"), py::arg("open") = true, ref,
                     "Rows under a heading that folds them away.");
        section
                .def(py::init<std::string, bool>(), py::arg("title"), py::arg("open") = true)
                .def_property("open", &Section::isOpen, &Section::setOpen);

        py::class_<RendererSettings, Fields, std::shared_ptr<RendererSettings>>(
                m, "RendererSettings",
                "What a renderer can be set to while the program runs: a line with the frame rate, and a folded section with the tone map, "
                "the exposure and, for a VulkanRenderer, the upscaler, the lighting, the camera, the effects and the timings. With the scene "
                "its height fog is among them. Put it into a panel: panel.body.add(tp.ui.RendererSettings(renderer, scene=scene)).")
                .def(py::init([](const py::object& renderer, const std::string& title, bool open, const std::shared_ptr<Scene>& scene) {
                         return scene ? std::make_shared<RendererSettings>(rendererOf(renderer), *scene, title, open)
                                      : std::make_shared<RendererSettings>(rendererOf(renderer), title, open);
                     }),
                     py::arg("renderer"), py::arg("title") = "Renderer settings", py::arg("open") = false, py::arg("scene") = nullptr,
                     py::keep_alive<1, 2>(), py::keep_alive<1, 5>())
                .def_property_readonly("section", &RendererSettings::section, ref, "Where the settings are, to add rows of your own to.");

        py::class_<Panel, Fields, std::shared_ptr<Panel>>(m, "Panel", "A box with a title and rows. On the root it floats at the top left until its style says otherwise, and with a title it is then moved by it and folded by the arrow in it.")
                .def(py::init([](const std::string& title, std::optional<bool> movable, std::optional<bool> collapsible, bool resizable) {
                         auto p = std::make_shared<Panel>(title);
                         if (movable) p->setMovable(*movable);
                         if (collapsible) p->setCollapsible(*collapsible);
                         p->setResizable(resizable);
                         return p;
                     }),
                     py::arg("title") = "", py::arg("movable") = py::none(), py::arg("collapsible") = py::none(), py::arg("resizable") = false,
                     "movable: dragged by its title. collapsible: folded by a double click on it, and on the root by its arrow. "
                     "Left as None, both are what a panel floating on the root with a title is: True.")
                .def_property("collapsed", &Panel::collapsed, &Panel::setCollapsed)
                .def_property_readonly("movable", &Panel::movable, "As it was told, or as it floats.")
                .def_property_readonly("collapsible", &Panel::collapsible, "As it was told, or as it floats.");

        py::class_<Dialog, Panel, std::shared_ptr<Dialog>>(m, "Dialog", "A window that keeps everything else from being used until it is answered. Made by Document.open_dialog().")
                .def("action", [](Dialog& d, const std::string& text, const py::object& on_click, bool primary) -> Button& { return d.action(text, action(on_click), primary); },
                     py::arg("text"), py::arg("on_click") = py::none(), py::arg("primary") = false, ref, "A button at the foot, which closes the dialog and then calls. Enter presses the primary one.")
                .def("on_cancel", [](Dialog& d, const py::function& f) -> Dialog& { return d.onCancel(action(f)); }, py::arg("handler"), ref, "Called when Escape closes it.")
                .def("close", &Dialog::close);

        py::class_<FileDialog, Dialog, std::shared_ptr<FileDialog>>(m, "FileDialog", "Folders and files to choose one from, to open or to save. Made by Document.open_file_dialog().")
                .def("show", &FileDialog::show, py::arg("folder"), "Shows what is in another folder.")
                .def_property_readonly("folder", &FileDialog::folder)
                .def_property_readonly("names", [](const FileDialog& d) {
                    std::vector<std::string> names;
                    for (const auto& e : d.entries()) names.push_back(FileDialog::utf8(e.name));
                    return names;
                }, "What is shown: the folders, then the files.")
                .def_property_readonly("name_field", &FileDialog::nameField, ref, "Where the name is typed.")
                .def("accept", &FileDialog::accept, "What Enter and the Open or Save button do: into the folder named or chosen, or done with the file.");

        py::class_<Divider, Element, std::shared_ptr<Divider>>(
                m, "Divider",
                "The border between the elements before and after it in a row or a column, which the user drags to make "
                "one larger and the other smaller. A double click goes back to the sizes they had at first.")
                .def(py::init<>());

        py::class_<Dock, Element, std::shared_ptr<Dock>>(
                m, "Dock",
                "The frame of an application: panels at the sides of a view, resized by the borders between them and "
                "dragged by their titles to another side, into the open, or onto another panel, to share its place with "
                "a tab for each. A side is 'left', 'right', 'bottom', or None for floating.")
                .def(py::init<>())
                .def_property_readonly("center", &Dock::center, ref, "What the panels leave; its bounds are where the scene shows.")
                .def("add_panel", [](Dock& d, const std::string& title, const std::optional<std::string>& at) -> Panel& { return d.addPanel(title, side(at)); },
                     py::arg("title"), py::arg("side") = "left", ref, "A new panel, after those already at that side.")
                .def("add_panel", [](Dock& d, const std::string& title, Panel& onto) -> Panel& { return d.addPanel(title, onto); },
                     py::arg("title"), py::arg("onto"), ref, "A new panel in the place of another, as the last tab there and not in front.")
                .def("dock", [](Dock& d, Panel& panel, const std::string& at, int index) { d.dock(panel, side(at), index); },
                     py::arg("panel"), py::arg("side"), py::arg("index") = -1,
                     "Puts a panel at a side, as number `index` there (below 0: last). Panels that share a place count as one.")
                .def("dock", [](Dock& d, Panel& panel, Panel& onto, int index) { d.dock(panel, onto, index); },
                     py::arg("panel"), py::arg("onto"), py::arg("index") = -1,
                     "Puts a panel in the place of another, docked or floating, as tab number `index` (below 0: last), and in front.")
                .def("undock", [](Dock& d, Panel& panel, float x, float y) { d.undock(panel, {x, y}); }, py::arg("panel"), py::arg("x"), py::arg("y"),
                     "Lets a panel float, its upper left corner there, counted from that of the dock.")
                .def("select", &Dock::select, py::arg("panel"), "Brings a panel to the front, of those that share its place and of what floats.")
                .def("is_selected", &Dock::selected, py::arg("panel"), "Whether it is in front of those that share its place. Alone it is.")
                .def("sharing", &Dock::sharing, py::arg("panel"), ref, "The panels that share its place, itself among them, in the order of the tabs.")
                .def("side_of", [](const Dock& d, const Panel& panel) { return name(d.sideOf(panel)); }, py::arg("panel"))
                .def("panels", [](const Dock& d, const std::optional<std::string>& at) { return d.panels(side(at)); }, py::arg("side"), ref, "Those at a side, in order.")
                .def("set_side_size", [](Dock& d, const std::string& at, float size) { d.setSideSize(side(at), size); }, py::arg("side"), py::arg("size"),
                     "The width of the left or right side, the height of the bottom one.")
                .def("layout", &Dock::layout,
                     "Where every panel is and how large, as text to keep: which side, the order, the tabs, the sizes, what floats "
                     "where, what is folded. A panel goes by its id, or by its title if it has none.")
                .def("set_layout", &Dock::setLayout, py::arg("text"),
                     "Arranges the panels as that text says. What it names and is not there is skipped, and a panel it does not name "
                     "stays where it is. False, and nothing changed, if it cannot be read.")
                .def("remember_in", &Dock::rememberIn, py::arg("file"),
                     "Arranges the panels as they were when the program last ran, and keeps the file up to date from now on. Call it "
                     "when the panels are there.");

        py::class_<Tabs, Element, std::shared_ptr<Tabs>>(m, "Tabs")
                .def(py::init<>())
                .def("add_page", [](Tabs& t, const std::string& name, const py::object& on_close) -> Fields& {
                         if (on_close.is_none()) return t.addPage(name);
                         return t.addPage(name, [f = keep(on_close)] {
                             bool goes = false;
                             guarded("threepp.ui tab", [&] {
                                 const py::object said = (*f)();
                                 goes = said.is_none() || py::bool_(said);
                             });
                             return goes;
                         });
                     },
                     py::arg("name"), py::arg("on_close") = py::none(), ref,
                     "Adds a page and returns it to be filled. With on_close() it has a cross, and stays if that returns False.")
                .def("remove_page", &Tabs::removePage, py::arg("page"))
                .def("set_page_name", &Tabs::setPageName, py::arg("page"), py::arg("name"))
                .def_property_readonly("count", &Tabs::count)
                .def_property("selected", &Tabs::selected, &Tabs::select)
                .def("on_change", [](Tabs& t, const py::function& f) -> Tabs& { return t.onChange(listener<int>(f)); }, py::arg("handler"), ref);

        // ---- Document ----------------------------------------------------------

        py::class_<Document>(m, "Document",
                             "The interface of a window, laid over what the renderer drew. What the pointer does over it stays there: "
                             "OrbitControls and the canvas's callbacks do not hear of it, nor of the keys while a text field has the keyboard.")
                .def(py::init([](Canvas& canvas) { return std::make_unique<Document>(canvas); }), py::arg("canvas"), py::keep_alive<1, 2>())
                .def(py::init([](float width, float height, float scale) {
                         auto d = std::make_unique<Document>(width * scale, height * scale);
                         d->setSize(width * scale, height * scale, scale);
                         return d;
                     }),
                     py::arg("width"), py::arg("height"), py::arg("scale") = 1.f,
                     "On its own, without a window: for picture(), and for tests that give it input with pointer_move() and the like.")
                .def_property_readonly("root", &Document::root, ref, "Fills the window and lets the pointer through. A column.")
                .def("add", [](Document& d, const std::shared_ptr<Element>& child) {
                         if (!child) throw py::type_error("add: an Element is wanted, not None");
                         d.root().append(child);
                         return child;
                     },
                     py::arg("child"), "Appends an element to the root and returns it.")
                .def("find", [](const Document& d, const std::string& id) { return d.find(id); }, py::arg("id"), ref, "The element with that id, or None.")
                .def("load", [](Document& d, const std::string& html) { d.load(html); }, py::arg("html"),
                     "Adds elements written as HTML, and the rules of any <style> in it.")
                .def("add_style_sheet", [](Document& d, const std::string& css) { d.addStyleSheet(css); }, py::arg("css"), "CSS rules over the default look.")
                .def("clear_style_sheets", &Document::clearStyleSheets, "Back to the default look.")
                .def("set_variable", &Document::setVariable, py::arg("name"), py::arg("value"), "A variable of the theme, ('--accent', '#e2702a') say.")
                .def("add_font", [](Document& d, const std::string& family, const Font& regular, const std::optional<Font>& bold) {
                         if (bold) d.addFont(family, regular, *bold);
                         else d.addFont(family, regular);
                     },
                     py::arg("family"), py::arg("regular"), py::arg("bold") = py::none(), "Names a font for font-family.")
                .def("render", [](Document& d, const py::object& renderer, std::optional<float> dt) { d.render(rendererOf(renderer), dt); },
                     py::arg("renderer"), py::arg("dt") = py::none(),
                     "Draws the interface over what the renderer drew last: after renderer.render(), and before a read_pixels() that is to "
                     "show it. dt: the time since the last frame, for a film made at its own pace; None takes the time that has passed.")
                .def("set_popups_apart", &Document::setPopupsApart, py::arg("apart"),
                     "With True, render() leaves out what is to lie over everything (menus, dialogs, tooltips, what is being dragged), and "
                     "render_popups() draws it: in a window that ImGui draws in as well, after the ImGui context's render().")
                .def("render_popups", [](Document& d, const py::object& renderer) { d.renderPopups(rendererOf(renderer)); }, py::arg("renderer"))
                .def("update", [](Document& d, float dt) { d.update(dt); }, py::arg("dt") = 0.f, "What render() does, short of drawing.")
                .def("picture", &picture, py::arg("background") = py::none(), "The interface drawn on the CPU, as (H, W, 4) uint8.")
                .def("set_scale", &Document::setScale, py::arg("scale"), "Pixels per UI unit; None follows the display's scaling.")
                .def_property_readonly("scale", &Document::scale)
                .def_property_readonly("size", [](const Document& d) { return Point(d.size().w, d.size().h); }, "(width, height) in UI units.")
                .def("set_size", &Document::setSize, py::arg("width"), py::arg("height"), py::arg("scale") = 1.f, "For a document without a window: pixels, and pixels per UI unit.")
                .def("anchor", [](Document& d, Element& element, const py::object& target, Camera& camera, const Vector3& offset) {
                         if (py::isinstance<Vector3>(target)) {
                             Vector3 p = target.cast<Vector3>();
                             d.anchor(element, p.add(offset), camera);
                         } else if (PyCallable_Check(target.ptr())) {
                             const auto f = keep(target);
                             d.anchor(element, [f, offset]() -> std::optional<Vector3> {
                                 std::optional<Vector3> out;
                                 guarded("threepp.ui anchor", [&] {
                                     const py::object p = (*f)();
                                     if (!p.is_none()) out = p.cast<Vector3>().add(offset);
                                 });
                                 return out; }, camera);
                         } else {
                             d.anchor(element, as_object3d(target), camera, offset);
                         }
                     },
                     py::arg("element"), py::arg("target"), py::arg("camera"), py::arg_v("offset", Vector3(), "Vector3(0, 0, 0)"), py::keep_alive<1, 4>(),
                     "Keeps an element at an Object3D, a Vector3, or where a function says (None hides it), as the camera sees it. Its centre goes "
                     "there; 'translate: -50% -100%' in its style stands it on the point. It goes behind the rest of the interface, unless a z-index lifts it, and is hidden behind the camera.")
                .def("unanchor", &Document::unanchor, py::arg("element"))
                .def_property_readonly("wants_pointer", &Document::wantsPointer, "True while the pointer is over the interface, or was pressed on it.")
                .def_property_readonly("wants_keyboard", &Document::wantsKeyboard, "True while a text field has the keyboard.")
                .def_property_readonly("focused", &Document::focused, ref)
                .def("open_menu", [](Document& d, const py::function& fill, const std::optional<Point>& at) { d.openMenu(filler(fill), at ? vec(*at) : d.pointer()); }, py::arg("fill"), py::arg("at") = py::none(),
                     "A menu filled by fill(menu), where the pointer is: for a right click in the scene.")
                .def_property_readonly("popup", &Document::popup, ref, "The menu that was opened last, or None.")
                .def("close_popup", &Document::closePopup)
                .def("open_dialog", [](Document& d, const std::string& title) -> Dialog& { return d.openDialog(title); }, py::arg("title"), ref, "A window in the middle that keeps the rest from being used. Fill it as any panel.")
                .def("open_file_dialog", [](Document& d, const std::string& title, const py::function& on_chosen, bool save, const std::optional<std::filesystem::path>& folder,
                                            const std::vector<std::string>& extensions, const std::string& name, bool hidden) -> FileDialog& {
                         FileDialog::Options options;
                         options.mode = save ? FileDialog::Mode::Save : FileDialog::Mode::Open;
                         if (folder) options.folder = *folder;
                         options.extensions = extensions;
                         options.name = name;
                         options.hidden = hidden;
                         return FileDialog::open(d, title, std::move(options), [f = keep(on_chosen)](const std::filesystem::path& file) {
                             guarded("threepp.ui file dialog", [&] { (*f)(file); });
                         });
                     },
                     py::arg("title"), py::arg("on_chosen"), py::arg("save") = false, py::arg("folder") = py::none(), py::arg("extensions") = std::vector<std::string>{},
                     py::arg("name") = "", py::arg("hidden") = false, ref,
                     "Folders and files to choose one from; on_chosen(path) with a pathlib.Path. save: the name is typed, a file that is there is asked about, "
                     "and the first of extensions ('.json') is added to a name without one. folder: where it starts; None: where the last one was left. "
                     "hidden: also what begins with a dot.")
                .def_property_readonly("dialog", &Document::dialog, ref)
                .def_property_readonly("pointer", [](const Document& d) { return std::make_pair(d.pointer().x, d.pointer().y); })
                .def_property_readonly("dragging", [](const Document& d) { return d.dragged() != nullptr; })
                .def("on_drop_in_scene", [](Document& d, const py::function& f) {
                         d.onDropInScene([f = keep(f)](const DragData& data) { guarded("threepp.ui drag", [&] { (*f)(data.kind, dragValue(data)); }); });
                     }, py::arg("handler"), "Calls handler(kind, value) with what is let go of outside the interface.")
                .def("drop", [](Document& d, const std::string& kind, const py::object& value) { return d.drop(dragData(kind, value, "")); }, py::arg("kind"), py::arg("value"),
                     "Gives something to what the pointer is over, as if it had been dragged there: a file from the desktop, say.")
                .def("element_at", [](const Document& d, float x, float y) { return d.elementAt({x, y}); }, py::arg("x"), py::arg("y"), ref)
                .def_property_readonly("stats", [](const Document& d) {
                    const auto& s = d.stats();
                    py::dict out;
                    out["styled"] = s.styled;
                    out["layouts"] = s.layouts;
                    out["paints"] = s.paints;
                    out["primitives"] = s.primitives;
                    out["elements"] = s.elements;
                    return out; }, "What the last whole second of frames cost: elements styled, layouts and repaints.")
                // Input by hand.
                .def("pointer_move", [](Document& d, float x, float y) { return d.pointerMove({x, y}); }, py::arg("x"), py::arg("y"), "Input by hand, in UI units. Returns whether the interface used it.")
                .def("pointer_down", [](Document& d, int button, bool shift) { return d.pointerDown(button, modsOf(shift, false, false)); }, py::arg("button") = 0, py::arg("shift") = false)
                .def("pointer_up", [](Document& d, int button) { return d.pointerUp(button); }, py::arg("button") = 0)
                .def("click", [](Document& d, float x, float y) {
                         d.pointerMove({x, y});
                         const bool used = d.pointerDown();
                         d.pointerUp();
                         return used;
                     },
                     py::arg("x"), py::arg("y"), "A move, a press and a release.")
                .def("wheel", [](Document& d, float dy, bool shift) { return d.wheel({0.f, dy}, modsOf(shift, false, false)); }, py::arg("notches"), py::arg("shift") = false)
                .def("press_key", [](Document& d, const std::string& key, bool shift, bool control, bool alt) {
                         const int mods = modsOf(shift, control, alt);
                         // keyFromName keeps to the keys a script polls; a text field needs these too.
                         static const std::map<std::string, Key> editing{{"BACKSPACE", Key::BACKSPACE}, {"DELETE", Key::DEL}, {"DEL", Key::DEL}, {"HOME", Key::HOME}, {"END", Key::END}, {"PAGE_UP", Key::PAGE_UP}, {"PAGE_DOWN", Key::PAGE_DOWN}, {"F2", Key::F2}};
                         const auto it = editing.find(key);
                         const Key k = it != editing.end() ? it->second : keyFromName(key);
                         if (k == Key::UNKNOWN) throw py::value_error("press_key: there is no key '" + key + "'");
                         const bool used = d.key(k, true, mods);
                         d.key(k, false, mods);
                         return used;
                     },
                     py::arg("key"), py::arg("shift") = false, py::arg("control") = false, py::arg("alt") = false)
                .def("type_text", [](Document& d, const std::string& text) {
                         bool used = false;
                         for (size_t pos = 0; pos < text.size();) used |= d.text(nextCodePoint(text, pos));
                         return used;
                     },
                     py::arg("text"));

        // ---- Surface -----------------------------------------------------------

        py::class_<Surface>(m, "Surface",
                            "An interface that stands in the scene: a panel on a machine, a screen in a cockpit. Add elements to its `ui`, its `mesh` to "
                            "the scene (or its `texture` to a material), and call update() every frame. Every renderer shows it, the path tracer too.")
                .def(py::init<float, float, float>(), py::arg("width"), py::arg("height"), py::arg("density") = 2.f,
                     "width and height in UI units, density texels to each.")
                .def_property_readonly("ui", &Surface::ui, py::return_value_policy::reference_internal)
                .def_property_readonly("texture", &Surface::texture)
                .def_property_readonly("mesh", &Surface::mesh, "A plane 1 wide, showing the texture as it is.")
                .def("set_background", [](Surface& s, const py::object& c) { s.setBackground(color(c)); }, py::arg("color"))
                .def("update", &Surface::update, py::arg("dt"), "Draws the texture again if anything has changed; returns whether it did.")
                .def("use_pointer", [](Surface& s, Canvas& canvas, Camera& camera, const std::vector<py::object>& occluders) {
                         std::vector<Object3D*> objects;
                         for (const auto& o : occluders) objects.push_back(as_object3d(o).get());
                         s.usePointer(canvas, camera, std::move(objects));
                     },
                     py::arg("canvas"), py::arg("camera"), py::arg("occluders") = std::vector<py::object>(),
                     py::keep_alive<1, 2>(), py::keep_alive<1, 3>(), py::keep_alive<1, 4>(),
                     "The window's pointer works the panel where its ray from the camera meets the mesh, unless an object in occluders is nearer.");

        m.def("light_theme", [] { return std::string(lightTheme()); }, "The light theme's variables, as CSS for add_style_sheet.");
    }

}// namespace threepp_py
