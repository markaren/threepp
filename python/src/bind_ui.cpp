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
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    namespace py = pybind11;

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

    template<class T>
    std::function<void(T)> listener(const py::object& f) {
        if (f.is_none()) return {};
        return [f = keep(f)](T value) { guarded("threepp.ui handler", [&] { (*f)(value); }); };
    }

    // What a control is bound to: an attribute of an object, an entry of a dict,
    // or nothing, when `target` is the value itself.
    template<class T>
    struct Target {

        T value;
        std::optional<ui::Binding<T>> binding;

        Target(const py::object& target, const py::object& name) {
            if (name.is_none()) {
                value = target.cast<T>();
                return;
            }
            const bool item = py::isinstance<py::dict>(target);
            const auto object = keep(target), key = keep(name);
            const auto get = [object, key, item]() -> T {
                return item ? py::object((*object)[*key]).cast<T>() : object->attr(key->cast<std::string>().c_str()).template cast<T>();
            };
            value = get();
            const auto last = std::make_shared<T>(value);
            binding.emplace(
                    [get, last]() -> T {
                        guarded("threepp.ui binding", [&] { *last = get(); });
                        return *last;
                    },
                    [object, key, item](const T& v) {
                        guarded("threepp.ui binding", [&] {
                            if (item) (*object)[*key] = py::cast(v);
                            else py::setattr(*object, key->cast<std::string>().c_str(), py::cast(v));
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
                {"pointerdown", T::PointerDown}, {"pointerup", T::PointerUp}, {"pointermove", T::PointerMove}, {"pointerenter", T::PointerEnter}, {"pointerleave", T::PointerLeave}, {"click", T::Click}, {"dblclick", T::DoubleClick}, {"wheel", T::Wheel}, {"keydown", T::KeyDown}, {"keyup", T::KeyUp}, {"text", T::Text}, {"focus", T::Focus}, {"blur", T::Blur}, {"change", T::Change}};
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

        py::class_<InputEvent>(m, "Event", "What a handler given to Element.on gets.")
                .def_property_readonly("type", [](const InputEvent& e) {
                    for (const auto& [name, type] : eventTypes()) {
                        if (type == e.type) return name;
                    }
                    return std::string();
                })
                .def_property_readonly("target", [](const InputEvent& e) { return e.target; }, ref)
                .def_property_readonly("position", [](const InputEvent& e) { return Point(e.position.x, e.position.y); }, "Of the pointer, (x, y) in the document.")
                .def_property_readonly("delta", [](const InputEvent& e) { return Point(e.delta.x, e.delta.y); }, "pointermove: since the last one. wheel: notches.")
                .def_readonly("button", &InputEvent::button, "0 left, 1 right, 2 middle.")
                .def_property_readonly("key", [](const InputEvent& e) { return keyName(e.key); }, "As Canvas.on_key_pressed names it.")
                .def_property_readonly("shift", [](const InputEvent& e) { return (e.mods & InputEvent::Shift) != 0; })
                .def_property_readonly("control", [](const InputEvent& e) { return (e.mods & InputEvent::Control) != 0; })
                .def_property_readonly("alt", [](const InputEvent& e) { return (e.mods & InputEvent::Alt) != 0; })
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
                .def("insert", &Element::insert, py::arg("index"), py::arg("child"))
                .def("remove", &Element::remove, "Takes the element out of its parent.")
                .def("clear", &Element::clear, "Removes all children.")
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
                                 // A copy, so that a handler may keep it.
                                 const auto copy = std::make_shared<InputEvent>(event);
                                 const py::object passed = py::cast(*copy, py::return_value_policy::copy);
                                 (*f)(passed);
                                 const auto& after = passed.cast<const InputEvent&>();
                                 event.stopped = after.stopped;
                                 event.handled = after.handled;
                             });
                         });
                     },
                     py::arg("type"), py::arg("handler"),
                     "Calls handler(event) on 'click', 'dblclick', 'pointerdown', 'pointerup', 'pointermove', 'pointerenter', "
                     "'pointerleave', 'wheel', 'keydown', 'keyup', 'text', 'focus', 'blur' or 'change', of this element and of those in it. "
                     "Returns an id for off().")
                .def("off", &Element::off, py::arg("id"))
                .def("on_click", [](Element& e, const py::function& f) -> Element& { return e.onClick(action(f)); }, py::arg("handler"), ref, "Calls handler() on a click. Returns self.")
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
                .def("on_change", [](Slider& s, const py::function& f) -> Slider& { return s.onChange(listener<float>(f)); }, py::arg("handler"), ref, "Calls handler(value) when the user changes it. Returns self.");

        py::class_<TextField, Element, std::shared_ptr<TextField>>(m, "TextField", "One line to type in; its text is `text`.")
                .def(py::init<std::string, std::string>(), py::arg("text") = "", py::arg("placeholder") = "")
                .def("select_all", &TextField::selectAll)
                .def("on_change", [](TextField& t, const py::function& f) -> TextField& { return t.onChange(listener<const std::string&>(f)); }, py::arg("handler"), ref, "Calls handler(text) at every edit. Returns self.")
                .def("on_submit", [](TextField& t, const py::function& f) -> TextField& { return t.onSubmit(listener<const std::string&>(f)); }, py::arg("handler"), ref, "Calls handler(text) at Enter. Returns self.");

        py::class_<NumberField, TextField, std::shared_ptr<NumberField>>(m, "NumberField")
                .def(py::init<double, double, int>(), py::arg("value") = 0.0, py::arg("step") = 1.0, py::arg("decimals") = -1)
                .def_property("value", &NumberField::value, &NumberField::setValue)
                .def("set_range", &NumberField::setRange, py::arg("min"), py::arg("max"))
                .def("on_change", [](NumberField& n, const py::function& f) -> NumberField& { return n.onChange(listener<double>(f)); }, py::arg("handler"), ref, "Calls handler(value) when the user changes it. Returns self.");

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
                .def(py::init<float>(), py::arg("value") = 0.f)
                .def_property("value", &Progress::value, &Progress::setValue);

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

        py::class_<PyPainter>(m, "Painter", "Draws in a Drawing. Lengths are UI units, colours '#rrggbb', 'rgba(..)', 0xrrggbb or (r, g, b[, a]).")
                .def("fill", [](const PyPainter& p, const std::tuple<float, float, float, float>& r, const py::object& c, float radius) { p.get().fill(rect(r), color(c), radius); },
                     py::arg("rect"), py::arg("color"), py::arg("radius") = 0.f, "A box (x, y, width, height).")
                .def("line", [](const PyPainter& p, const Point& a, const Point& b, float w, const py::object& c) { p.get().line(vec(a), vec(b), w, color(c)); },
                     py::arg("start"), py::arg("end"), py::arg("thickness"), py::arg("color"))
                .def("polyline", [](const PyPainter& p, const std::vector<Point>& points, float w, const py::object& c) { p.get().polyline(vecs(points), w, color(c)); },
                     py::arg("points"), py::arg("thickness"), py::arg("color"))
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
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("control"), "A row with a control of your own, which it returns.")
                .def("slider", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, float min, float max, float step, const py::object& on_change) {
                         const Target<float> t(target, attribute);
                         auto control = std::make_shared<Slider>(min, max, t.value, step);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<float>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("min") = 0.f, py::arg("max") = 1.f, py::arg("step") = 0.f, py::arg("on_change") = py::none(),
                     (std::string("A slider with its number next to it.") + kBoundDoc).c_str())
                .def("number", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, double step, const py::object& on_change) {
                         const Target<double> t(target, attribute);
                         auto control = std::make_shared<NumberField>(t.value, step);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<double>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::arg("step") = 0.1, py::arg("on_change") = py::none(),
                     (std::string("A number to type in.") + kBoundDoc).c_str())
                .def("checkbox", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<bool> t(target, attribute);
                         auto control = std::make_shared<Checkbox>("", t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<bool>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target") = false, py::arg("attribute") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("On or off.") + kBoundDoc).c_str())
                .def("select", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, std::vector<std::string> options, const py::object& on_change) {
                         const Target<int> t(target, attribute);
                         auto control = std::make_shared<Select>(std::move(options), t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<int>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target"), py::arg("attribute") = py::none(), py::kw_only(), py::arg("options"), py::arg("on_change") = py::none(),
                     (std::string("One of `options`, by its index.") + kBoundDoc).c_str())
                .def("text_field", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<std::string> t(target, attribute);
                         auto control = std::make_shared<TextField>(t.value);
                         if (t.binding) control->bind(*t.binding);
                         if (auto l = listener<const std::string&>(on_change)) control->onChange(std::move(l));
                         f.row(name, control);
                         return control;
                     },
                     py::arg("name"), py::arg("target") = py::str(""), py::arg("attribute") = py::none(), py::arg("on_change") = py::none(),
                     (std::string("Text to type in.") + kBoundDoc).c_str())
                .def("color", [](Fields& f, const std::string& name, const py::object& target, const py::object& attribute, const py::object& on_change) {
                         const Target<Color> t(target, attribute);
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

        py::class_<Panel, Fields, std::shared_ptr<Panel>>(m, "Panel", "A box with a title and rows. On the root it floats at the top left until its style says otherwise.")
                .def(py::init([](const std::string& title, bool movable, bool collapsible, bool resizable) {
                         auto p = std::make_shared<Panel>(title);
                         p->setMovable(movable);
                         p->setCollapsible(collapsible);
                         p->setResizable(resizable);
                         return p;
                     }),
                     py::arg("title") = "", py::arg("movable") = false, py::arg("collapsible") = false, py::arg("resizable") = false,
                     "movable: dragged by its title. collapsible: folded by a double click on it. resizable: pulled by its edges.")
                .def_property("collapsed", &Panel::collapsed, &Panel::setCollapsed);

        py::class_<Divider, Element, std::shared_ptr<Divider>>(
                m, "Divider",
                "The border between the elements before and after it in a row or a column, which the user drags to make "
                "one larger and the other smaller. A double click goes back to the sizes they had at first.")
                .def(py::init<>());

        py::class_<Dock, Element, std::shared_ptr<Dock>>(
                m, "Dock",
                "The frame of an application: panels at the sides of a view, resized by the borders between them and "
                "dragged by their titles to another side, or into the open. A side is 'left', 'right', 'bottom', or "
                "None for floating.")
                .def(py::init<>())
                .def_property_readonly("center", &Dock::center, ref, "What the panels leave; its bounds are where the scene shows.")
                .def("add_panel", [](Dock& d, const std::string& title, const std::optional<std::string>& at) -> Panel& { return d.addPanel(title, side(at)); },
                     py::arg("title"), py::arg("side") = "left", ref, "A new panel, after those already at that side.")
                .def("dock", [](Dock& d, Panel& panel, const std::string& at, int index) { d.dock(panel, side(at), index); },
                     py::arg("panel"), py::arg("side"), py::arg("index") = -1, "Puts a panel at a side, as number `index` there (below 0: last).")
                .def("undock", [](Dock& d, Panel& panel, float x, float y) { d.undock(panel, {x, y}); }, py::arg("panel"), py::arg("x"), py::arg("y"),
                     "Lets a panel float, its upper left corner there, counted from that of the dock.")
                .def("side_of", [](const Dock& d, const Panel& panel) { return name(d.sideOf(panel)); }, py::arg("panel"))
                .def("panels", [](const Dock& d, const std::optional<std::string>& at) { return d.panels(side(at)); }, py::arg("side"), ref, "Those at a side, in order.")
                .def("set_side_size", [](Dock& d, const std::string& at, float size) { d.setSideSize(side(at), size); }, py::arg("side"), py::arg("size"),
                     "The width of the left or right side, the height of the bottom one.");

        py::class_<Tabs, Element, std::shared_ptr<Tabs>>(m, "Tabs")
                .def(py::init<>())
                .def("add_page", [](Tabs& t, const std::string& name) -> Fields& { return t.addPage(name); }, py::arg("name"), ref, "Adds a page and returns it to be filled.")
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
                .def("wheel", [](Document& d, float dy) { return d.wheel({0.f, dy}); }, py::arg("notches"))
                .def("press_key", [](Document& d, const std::string& key, bool shift, bool control, bool alt) {
                         const int mods = modsOf(shift, control, alt);
                         // keyFromName keeps to the keys a script polls; a text field needs these too.
                         static const std::map<std::string, Key> editing{{"BACKSPACE", Key::BACKSPACE}, {"DELETE", Key::DEL}, {"DEL", Key::DEL}, {"HOME", Key::HOME}, {"END", Key::END}};
                         const auto it = editing.find(key);
                         const Key k = it != editing.end() ? it->second : keyFromName(key);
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
