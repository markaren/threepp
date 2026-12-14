// threepp.plot: figures (threepp/plot).
//
//   import threepp.plot as plt
//   fig = plt.Figure("Step response", x_label="time [s]")
//   fig.line(t, y, label="measured")
//   fig.save("step.png")
//   fig.show()
//
// Everything that takes numbers takes anything numpy can make an array of. The first
// column of dates (numpy.datetime64, datetime, pandas) turns the x axis into time.
#include "bindings.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/plot/plot.hpp"
#include "threepp/textures/Image.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

    // What a setting gives back: what it was called on, and a type checker knows it.
    struct Same: pybind11::object {
        explicit Same(pybind11::object o): object(std::move(o)) {}
    };

}// namespace

template<>
struct pybind11::detail::handle_type_name<Same> {
    static constexpr auto name = const_name("typing_extensions.Self");
};

namespace {

    namespace py = pybind11;
    using namespace threepp::plot;
    using threepp::ui::Rgba;
    using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

    // ---- What Python gives -----------------------------------------------------------

    bool given(const py::object& o) { return !o.is_none(); }

    // What can be gone through only once, as a list.
    py::object kept(const py::object& o) {
        if (PyIter_Check(o.ptr())) return py::list(o);
        return o;
    }

    [[noreturn]] void refuse(const py::object& o) { throw py::type_error("plot: expected numbers, got " + std::string(py::str(py::type::of(o)))); }

    // As an array of numpy's; what is masked is NaN or no date.
    py::array array(const py::object& from) {
        const auto np = py::module_::import("numpy");
        py::object o = kept(from);
        if (py::isinstance(o, np.attr("ma").attr("MaskedArray"))) {
            o = o.attr("dtype").attr("kind").cast<std::string>() == "M" ? o.attr("filled")(np.attr("datetime64")("NaT")) : o.attr("astype")("float64").attr("filled")(std::nan(""));
        }
        py::array a = py::array::ensure(o);
        // One object, and not what it holds: the values of a dict.
        if (a && a.ndim() == 0 && a.dtype().kind() == 'O' && py::hasattr(o, "__iter__") && !py::isinstance<py::dict>(o)) a = py::array::ensure(py::list(o));
        if (!a) {
            PyErr_Clear();
            refuse(from);
        }
        return a;
    }

    // Dates as seconds since 1970, or nothing if they are not dates.
    std::optional<py::array> seconds(const py::array& a) {
        const auto np = py::module_::import("numpy");
        const auto since = [&](const py::object& dates) {
            const py::object us = dates.attr("astype")("datetime64[us]");
            return py::array(np.attr("where")(np.attr("isnat")(us), std::nan(""), us.attr("astype")("int64").attr("astype")("float64").attr("__truediv__")(1.0e6)));
        };
        const char kind = a.dtype().kind();
        if (kind == 'M') return since(a);
        if (kind != 'O') return std::nullopt;
        const py::list all(a.attr("ravel")());
        const auto first = std::find_if(all.begin(), all.end(), [](const py::handle& d) { return !d.is_none(); });
        if (first == all.end() || !py::isinstance(*first, py::module_::import("datetime").attr("date"))) return std::nullopt;
        if (!py::hasattr(*first, "tzinfo") || (*first).attr("tzinfo").is_none()) return since(a);
        py::list out;
        for (const auto& d : all) out.append(d.is_none() ? py::object(py::float_(std::nan(""))) : d.attr("timestamp")());
        return py::array(np.attr("array")(out, "float64"));
    }

    Values values(const py::object& o, bool* dates = nullptr) {
        if (!given(o)) return {};
        py::array a = array(o);
        if (a.dtype().kind() == 'U' || a.dtype().kind() == 'S') throw py::type_error("plot: expected numbers, got text. Names go to bars(), box() and violin(), or to x_ticks()");
        if (auto s = seconds(a)) {
            if (dates) *dates = true;
            a = *s;
        }
        const Array numbers = Array::ensure(a);
        if (!numbers) refuse(o);
        return std::vector<double>(numbers.data(), numbers.data() + numbers.size());
    }

    // The x of a plot, whose axis is of time if they are dates.
    Values along(Axes& axes, const py::object& o) {
        bool dates = false;
        auto v = values(o, &dates);
        if (dates) axes.xTime();
        return v;
    }

    double number(Axes& axes, const py::object& o) {
        if (py::isinstance<py::float_>(o) || py::isinstance<py::int_>(o)) return o.cast<double>();
        const auto v = along(axes, py::make_tuple(o));
        return v[0];
    }

    Ink ink(const py::object& c) {
        if (!given(c)) return {};
        if (py::isinstance<py::str>(c)) return {c.cast<std::string>()};
        if (py::isinstance<py::int_>(c)) return {c.cast<int>()};
        if (py::isinstance<threepp::Color>(c)) return {c.cast<threepp::Color>()};
        const auto v = c.cast<std::vector<float>>();
        if (v.size() != 3 && v.size() != 4) throw py::value_error("plot: a colour has three or four channels");
        return {Rgba(v[0], v[1], v[2], v.size() == 4 ? v[3] : 1.f)};
    }

    std::vector<Ink> inks(const py::object& o) {
        std::vector<Ink> out;
        if (!given(o)) return out;
        if (py::isinstance<py::str>(o)) throw py::type_error("plot: colors is a list of colours; color is one");
        for (const auto& c : o) out.push_back(ink(py::reinterpret_borrow<py::object>(c)));
        return out;
    }

    Colormap colormap(const py::object& o, const char* otherwise = "viridis") {
        if (!given(o)) return {otherwise};
        if (py::isinstance<py::str>(o)) return {o.cast<std::string>()};
        if (py::isinstance<Colormap>(o)) return o.cast<Colormap>();
        std::vector<Rgba> colors;
        for (const auto& c : o) colors.push_back(*ink(py::reinterpret_borrow<py::object>(c)));
        return Colormap(std::move(colors));
    }

    std::optional<Range> range(const py::object& o) {
        if (!given(o)) return std::nullopt;
        const auto v = values(o);
        if (v.size() != 2) throw py::value_error("plot: a range is (low, high)");
        return Range{v[0], v[1]};
    }

    template<class T>
    T named(const py::object& o, const char* what, const std::vector<std::pair<const char*, T>>& names, T none) {
        if (!given(o)) return none;
        if (py::isinstance<T>(o)) return o.cast<T>();
        const auto name = o.cast<std::string>();
        std::string known;
        for (const auto& [n, v] : names) {
            if (name == n) return v;
            known += (known.empty() ? "'" : ", '") + std::string(n) + "'";
        }
        throw py::value_error(std::string("plot: ") + what + " is one of " + known + ", not '" + name + "'");
    }

    Dash dash(const py::object& o) {
        return named<Dash>(o, "dash", {{"solid", Dash::Solid}, {"-", Dash::Solid}, {"dashed", Dash::Dashed}, {"--", Dash::Dashed}, {"dotted", Dash::Dotted}, {":", Dash::Dotted}, {"dashdot", Dash::DashDot}, {"-.", Dash::DashDot}}, Dash::Solid);
    }

    Step step(const py::object& o) {
        return named<Step>(o, "step", {{"after", Step::After}, {"before", Step::Before}, {"middle", Step::Middle}}, Step::None);
    }

    Legend legend(const py::object& o) {
        return named<Legend>(o, "a legend's place", {{"top", Legend::Top}, {"ends", Legend::Ends}, {"right", Legend::Right}, {"inside", Legend::Inside}}, Legend::None);
    }

    std::optional<Marker> marker(const py::object& o) {
        if (!given(o)) return std::nullopt;
        return named<Marker>(o, "marker",
                             {{"circle", Marker::Circle}, {"o", Marker::Circle}, {"square", Marker::Square}, {"s", Marker::Square}, {"diamond", Marker::Diamond}, {"D", Marker::Diamond}, {"triangle", Marker::TriangleUp}, {"^", Marker::TriangleUp}, {"triangle_down", Marker::TriangleDown}, {"v", Marker::TriangleDown}, {"plus", Marker::Plus}, {"+", Marker::Plus}, {"cross", Marker::Cross}, {"x", Marker::Cross}, {"star", Marker::Star}, {"*", Marker::Star}, {"hexagon", Marker::Hexagon}, {"h", Marker::Hexagon}},
                             Marker::Circle);
    }

    Theme theme(const py::object& o) {
        if (py::isinstance<Theme>(o)) return o.cast<Theme>();
        return Theme::named(o.cast<std::string>());
    }

    // The ends of evenly spaced coordinates, or (low, high) as they are. Those of `axes`
    // are its x, and may be dates.
    std::optional<Range> ends(const py::object& o, py::ssize_t count, const char* name, Axes* axes = nullptr) {
        if (!given(o)) return std::nullopt;
        const auto v = axes ? along(*axes, o) : values(o);
        if (v.size() == 2) return Range{v[0], v[1]};
        if (static_cast<py::ssize_t>(v.size()) != count) throw py::value_error(std::string("plot: ") + std::to_string(v.size()) + " " + name + " for " + std::to_string(count) + " columns or rows");
        const double step = (v[v.size() - 1] - v[0]) / static_cast<double>(v.size() - 1);
        for (size_t i = 0; i < v.size(); ++i) {
            if (std::abs(v[i] - (v[0] + step * static_cast<double>(i))) > 0.01 * std::abs(step)) throw py::value_error(std::string("plot: the ") + name + " of a grid are evenly spaced, or (low, high)");
        }
        return Range{v[0], v[v.size() - 1]};
    }

    Grid grid(const py::object& z, const py::object& x = py::none(), const py::object& y = py::none(), Axes* axes = nullptr) {
        if (py::isinstance<Grid>(z)) return z.cast<Grid>();
        const Array a = Array::ensure(array(z));
        if (!a) refuse(z);
        if (a.ndim() != 2) throw py::value_error("plot: a grid has two dimensions, [row, column]; this has " + std::to_string(a.ndim()));
        return {static_cast<int>(a.shape(1)), static_cast<int>(a.shape(0)), std::vector<double>(a.data(), a.data() + a.size()), ends(x, a.shape(1), "x", axes), ends(y, a.shape(0), "y")};
    }

    // {"name": values, ...}, or names beside a list of them.
    std::pair<std::vector<std::string>, std::vector<Values>> groups(const py::object& data, const py::object& names) {
        std::pair<std::vector<std::string>, std::vector<Values>> out;
        if (py::isinstance<py::dict>(data)) {
            for (const auto& [k, v] : data.cast<py::dict>()) {
                out.first.push_back(py::str(k));
                out.second.push_back(values(py::reinterpret_borrow<py::object>(v)));
            }
            return out;
        }
        for (const auto& v : data) out.second.push_back(values(py::reinterpret_borrow<py::object>(v)));
        if (given(names)) out.first = names.cast<std::vector<std::string>>();
        else for (size_t i = 0; i < out.second.size(); ++i) out.first.push_back(std::to_string(i + 1));
        return out;
    }

    // Names, if that is what it holds.
    std::optional<std::vector<std::string>> texts(const py::object& o) {
        if (!given(o) || py::isinstance<py::array>(o)) {
            if (given(o) && o.cast<py::array>().dtype().kind() == 'U') return o.attr("tolist")().cast<std::vector<std::string>>();
            return std::nullopt;
        }
        if (py::isinstance<py::str>(o)) return std::nullopt;
        std::vector<std::string> out;
        for (const auto& v : o) {
            if (!py::isinstance<py::str>(v)) return std::nullopt;
            out.push_back(v.cast<std::string>());
        }
        return out.empty() ? std::nullopt : std::optional(out);
    }

    py::bytes bytes(const std::string& s) { return {s.data(), s.size()}; }

    // A setting that gives back what it was called on, a Figure if it was one.
    template<class Self, class F, class A, class... Args, class... Extra>
    void chainedImpl(Self& c, const char* name, F f, void (F::*)(A&, Args...) const, const Extra&... extra) {
        c.def(name, [f](py::object self, Args... args) {
            f(self.cast<A&>(), std::forward<Args>(args)...);
            return Same(std::move(self));
        }, extra...);
    }
    template<class Self, class F, class... Extra>
    void chained(Self& c, const char* name, F f, const Extra&... extra) {
        chainedImpl(c, name, f, &F::operator(), extra...);
    }

    // One of the axes in fig[row, col]: an index, or a slice for several.
    std::pair<int, int> span(const py::handle& index, int count) {
        if (!py::isinstance<py::slice>(index)) {
            const int i = index.cast<int>();
            return {i < 0 ? i + count : i, 1};
        }
        const auto part = [&](const char* name) { return index.attr(name); };
        const int from = part("start").is_none() ? 0 : part("start").cast<int>(), to = part("stop").is_none() ? count : part("stop").cast<int>();
        if (!part("step").is_none() || to <= from) throw py::index_error("plot: cells are fig[row, col] or a range of them, fig[0, 0:2]");
        return {from, to - from};
    }

}// namespace

namespace threepp_py {

    void init_plot(py::module_& root) {

        py::module_ m = root.def_submodule("plot", "Figures: charts in two and three dimensions, in files, windows and interfaces.");
        // So that `from threepp.threepp.plot import ...` finds it.
        py::module_::import("sys").attr("modules")[m.attr("__name__")] = m;

        const auto none = py::none();

        // ---- Looks ----

        py::class_<Colormap>(m, "Colormap", "Numbers to colours: a name ('viridis', 'magma', 'ice', 'ember', 'blues', 'balance', 'compass', 'terrain', ...; '_r' turns it round) or a list of colours.")
                .def(py::init([](const py::object& o) { return colormap(o); }), py::arg("colors") = "viridis")
                .def("__call__", [](const Colormap& c, double t) { const Rgba k = c(t); return std::make_tuple(k.r, k.g, k.b, k.a); }, py::arg("t"), "(r, g, b, a) at t, from 0 to 1.")
                .def("reversed", &Colormap::reversed)
                .def_static("names", &Colormap::names);
        py::implicitly_convertible<py::str, Colormap>();

        const auto paint = [](Rgba Theme::*field) {
            return std::pair{[field](const Theme& t) { const Rgba& c = t.*field; return std::make_tuple(c.r, c.g, c.b, c.a); }, [field](Theme& t, const py::object& c) { t.*field = *ink(c); }};
        };
        auto themeClass = py::class_<Theme>(m, "Theme", "The colours and sizes that do not belong to the data.");
        themeClass.def(py::init([](const std::string& name) { return Theme::named(name); }), py::arg("name") = "dark", "'dark', 'light', 'paper' or 'neon'.");
        for (const auto& [name, field] : {std::pair{"background", &Theme::background}, std::pair{"text", &Theme::text}, std::pair{"muted", &Theme::muted}, std::pair{"grid", &Theme::grid}, std::pair{"axis", &Theme::axis}}) {
            const auto [get, set] = paint(field);
            themeClass.def_property(name, get, set);
        }
        themeClass
                .def_property("series", [](const Theme& t) { std::vector<std::tuple<float, float, float, float>> out; for (const auto& c : t.series) out.emplace_back(c.r, c.g, c.b, c.a); return out; },
                              [](Theme& t, const py::object& colors) {
                                  std::vector<Rgba> out;
                                  for (const auto& c : inks(colors)) out.push_back(*c);
                                  if (out.empty()) throw py::value_error("plot: a theme has one series colour or more");
                                  t.series = std::move(out);
                              },
                              "The colours marks take, in this order.")
                .def_readwrite("font_size", &Theme::fontSize)
                .def_readwrite("title_size", &Theme::titleSize)
                .def_readwrite("glow", &Theme::glow);

        m.def("set_theme", [](const py::object& t) { Theme::setDefault(theme(t)); }, py::arg("theme"), "The theme of figures that are given none: 'dark' (at first), 'light', 'paper', 'neon' or a Theme.");

        // ---- Marks ----

        py::class_<Mark, std::shared_ptr<Mark>>(m, "Mark", "Something drawn in axes.")
                .def_property("label", &Mark::label, &Mark::setLabel)
                .def_property("visible", &Mark::visible, &Mark::setVisible)
                .def("set_color", [](Mark& s, const py::object& c) { s.setColor(ink(c)); }, py::arg("color"), "None gives it back the theme's.");

        py::class_<Series, Mark, std::shared_ptr<Series>>(m, "Series", "A mark with samples, which can change.")
                .def("add", &Series::add, py::arg("x"), py::arg("y"), "Append a sample. A NaN leaves a gap.")
                .def("set", [](Series& s, const py::object& x, const py::object& y) { given(y) ? s.set(values(x), values(y)) : s.set(values(x)); }, py::arg("x"), py::arg("y") = none, "Replace the samples: set(x, y), or set(y) against 0, 1, 2, ...")
                .def("clear", &Series::clear)
                .def("__len__", &Series::size)
                .def_property_readonly("x", [](const Series& s) { return py::array_t<double>(static_cast<py::ssize_t>(s.size()), s.xs().data()); })
                .def_property_readonly("y", [](const Series& s) { return py::array_t<double>(static_cast<py::ssize_t>(s.size()), s.ys().data()); });

        py::class_<Field, Mark, std::shared_ptr<Field>>(m, "Field", "A mark on a grid, which can change.")
                .def("set", [](Field& f, const py::object& z) {
                    auto g = grid(z);
                    // One that counts its columns and rows goes on doing so.
                    const Grid& was = f.grid();
                    if (g.cols == was.cols || was.x != Range{0, was.cols - 1}) g.x = was.x;
                    if (g.rows == was.rows || was.y != Range{0, was.rows - 1}) g.y = was.y;
                    f.set(std::move(g));
                }, py::arg("z"), "Replace the values [row, column], over the same x and y.");

        // ---- Axes ----

        auto axes = py::class_<Axes>(m, "Axes", "One plot of a Figure, from fig[row, col].");

        axes.def("line", [](Axes& a, const py::object& x, const py::object& y, const std::string& label, const py::object& color, float width, const py::object& d, float fill, const py::object& mark, float size, const py::object& st, const py::object& v, const py::object& map, const py::object& r, const std::string& colorLabel, std::optional<float> glow, float opacity) {
            LineStyle s{.label = label, .color = ink(color), .width = width, .dash = dash(d), .fill = fill, .marker = marker(mark), .size = size, .step = step(st), .values = values(v), .map = colormap(map), .range = range(r), .colorLabel = colorLabel, .glow = glow, .opacity = opacity};
            if (!given(x) && !given(y)) return a.line(std::move(s));
            if (!given(x) || !given(y)) return a.line(values(given(x) ? x : y), std::move(s));
            return a.line(along(a, x), values(y), std::move(s)); },
                 py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("width") = 2.0, py::arg("dash") = none, py::arg("fill") = 0.0, py::arg("marker") = none, py::arg("size") = 7.0, py::arg("step") = none, py::arg("values") = none, py::arg("map") = none, py::arg("range") = none, py::arg("color_label") = "", py::arg("glow") = none, py::arg("opacity") = 1.0,
                 "A line: line(x, y), line(y), or line() to add(x, y) to.\n\n"
                 "dash is '-', '--', ':' or '-.'; fill the opacity of the area down to zero; marker 'o', 's', 'D', '^', 'v', '+', 'x', '*' or 'h'; "
                 "step 'after', 'before' or 'middle'. values, one for each point, colour it by map.");

        axes.def("function", [](Axes& a, const py::object& f, double from, double to, const std::string& label, const py::object& color, float width, const py::object& d, float fill, float opacity, int count) {
            const py::object x = py::module_::import("numpy").attr("linspace")(from, to, count);
            py::object y;
            try {
                y = f(x);
            } catch (py::error_already_set&) {// one that takes a number at a time
                y = py::module_::import("numpy").attr("array")(py::module_::import("builtins").attr("list")(py::module_::import("builtins").attr("map")(f, x.attr("tolist")())));
            }
            if (py::array::ensure(y).size() != count) y = py::module_::import("numpy").attr("broadcast_to")(y, count);
            return a.line(values(x), values(y), {.label = label, .color = ink(color), .width = width, .dash = dash(d), .fill = fill, .opacity = opacity}); },
                 py::arg("f"), py::arg("start"), py::arg("stop"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("width") = 2.0, py::arg("dash") = none, py::arg("fill") = 0.0, py::arg("opacity") = 1.0, py::arg("count") = 600, "y = f(x), of an array or of one number at a time.");

        axes.def("scatter", [](Axes& a, const py::object& x, const py::object& y, const std::string& label, const py::object& color, float size, const py::object& mark, const py::object& sizes, const py::object& v, const py::object& map, const py::object& r, const std::string& colorLabel, float opacity, bool trend) {
            ScatterStyle s{.label = label, .color = ink(color), .size = size, .marker = marker(mark).value_or(Marker::Circle), .sizes = values(sizes), .values = values(v), .map = colormap(map), .range = range(r), .colorLabel = colorLabel, .opacity = opacity, .trend = trend};
            if (!given(x)) return a.scatter(std::move(s));
            return a.scatter(along(a, x), values(y), std::move(s)); },
                 py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("size") = 7.0, py::arg("marker") = none, py::arg("sizes") = none, py::arg("values") = none, py::arg("map") = none, py::arg("range") = none, py::arg("color_label") = "", py::arg("opacity") = 0.85, py::arg("trend") = false,
                 "Points. sizes makes each one's area follow a number, values its colour; trend draws the least-squares line.");

        axes.def("stem", [](Axes& a, const py::object& x, const py::object& y, const std::string& label, const py::object& color, float width, float size) {
            LineStyle s{.label = label, .color = ink(color), .width = width, .size = size};
            if (given(y)) return a.stem(along(a, x), values(y), std::move(s));
            const auto v = values(x);
            return a.stem(Values::linspace(0, static_cast<double>(v.size()) - 1, v.size()), v, std::move(s)); },
                 py::arg("x"), py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("width") = 2.0, py::arg("size") = 7.0, "A line from zero to each point.");

        axes.def("error_bars", [](Axes& a, const py::object& x, const py::object& y, const py::object& errors, const py::object& low, const std::string& label, const py::object& color, float width, float cap, const py::object& mark, float size) {
            return a.errorBars(along(a, x), values(y), values(errors), {.label = label, .color = ink(color), .low = values(low), .width = width, .cap = cap, .marker = marker(mark), .size = size}); },
                 py::arg("x"), py::arg("y"), py::arg("errors"), py::kw_only(), py::arg("low") = none, py::arg("label") = "", py::arg("color") = none, py::arg("width") = 1.5, py::arg("cap") = 5.0, py::arg("marker") = "o", py::arg("size") = 7.0, "Points with how far each may be off; low for another length downwards.");

        axes.def("band", [](Axes& a, const py::object& x, const py::object& low, const py::object& high, const std::string& label, const py::object& color, float opacity, float edge) {
            return a.band(along(a, x), values(low), values(high), {.label = label, .color = ink(color), .opacity = opacity, .edge = edge}); },
                 py::arg("x"), py::arg("low"), py::arg("high"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("opacity") = 0.22, py::arg("edge") = 0.0, "Between two lines: a tolerance, a confidence interval.");

        axes.def("stack", [](Axes& a, const py::object& x, const py::object& ys, const py::object& labels, const py::object& colors, bool share, float opacity) {
            auto [names, parts] = groups(ys, labels);
            if (!py::isinstance<py::dict>(ys) && !given(labels)) names.clear();
            return a.stack(along(a, x), std::move(parts), {.labels = std::move(names), .colors = inks(colors), .share = share, .opacity = opacity}); },
                 py::arg("x"), py::arg("ys"), py::kw_only(), py::arg("labels") = none, py::arg("colors") = none, py::arg("share") = false, py::arg("opacity") = 0.9, "Areas on top of each other, and downwards what is below zero: {'hydro': y, 'wind': y}, or a list of them and labels.");

        axes.def("bars", [](Axes& a, const py::object& which, const py::object& heights, const std::string& label, const py::object& color, bool horizontal, bool stacked, const py::object& from, const py::object& errors, bool numbers, const py::object& colors, float width, float opacity) {
            BarStyle s{.label = label, .color = ink(color), .horizontal = horizontal, .stacked = stacked, .from = values(from), .errors = values(errors), .numbers = numbers, .colors = inks(colors), .width = width, .opacity = opacity};
            const py::object names = kept(which);
            if (py::isinstance<py::dict>(names)) {
                std::vector<std::string> keys;
                std::vector<double> v;
                for (const auto& [k, value] : names.cast<py::dict>()) {
                    keys.push_back(py::str(k));
                    v.push_back(value.cast<double>());
                }
                return a.bars(std::move(keys), std::move(v), std::move(s));
            }
            if (!given(heights)) {
                const auto v = values(names);
                return a.bars(Values::linspace(0, static_cast<double>(v.size()) - 1, v.size()), v, std::move(s));
            }
            if (auto keys = texts(names)) return a.bars(std::move(*keys), values(heights), std::move(s));
            return a.bars(along(a, names), values(heights), std::move(s)); },
                 py::arg("names"), py::arg("heights") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("horizontal") = false, py::arg("stacked") = false, py::arg("from_") = none, py::arg("errors") = none, py::arg("numbers") = false, py::arg("colors") = none, py::arg("width") = 0.72, py::arg("opacity") = 1.0,
                 "Bars: bars({'a': 3, 'b': 5}), bars(names, heights) or bars(x, heights). Call it again for a second set beside the first, or stacked=True on top of it; bars of one name stand together. "
                 "from_ is where each starts, if not at zero: a range, a step of a plan.");

        axes.def("pie", [](Axes& a, const py::object& parts, const py::object& names, const py::object& colors, float hole, bool shares, const std::string& middle) {
            std::vector<std::string> keys;
            std::vector<double> v;
            if (py::isinstance<py::dict>(parts)) {
                for (const auto& [k, value] : parts.cast<py::dict>()) {
                    keys.push_back(py::str(k));
                    v.push_back(value.cast<double>());
                }
            } else {
                v = values(parts).data();
                keys = given(names) ? names.cast<std::vector<std::string>>() : std::vector<std::string>(v.size());
            }
            return a.pie(std::move(keys), std::move(v), {.colors = inks(colors), .hole = hole, .shares = shares, .middle = middle}); },
                 py::arg("parts"), py::kw_only(), py::arg("names") = none, py::arg("colors") = none, py::arg("hole") = 0.62, py::arg("shares") = true, py::arg("middle") = "", "Parts of a whole: pie({'a': 3, 'b': 5}). hole=0 has none; middle is said in it.");

        axes.def("histogram", [](Axes& a, const py::object& samples, const std::string& label, const py::object& color, int bins, const py::object& r, bool density, bool curve, float opacity) {
            return a.histogram(values(samples), {.label = label, .color = ink(color), .bins = bins, .range = range(r), .density = density, .curve = curve, .opacity = opacity}); },
                 py::arg("samples"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("bins") = 0, py::arg("range") = none, py::arg("density") = false, py::arg("curve") = false, py::arg("opacity") = 0.75, "How samples are distributed. Without bins there are as many as the data asks for; curve draws a smooth estimate over them.");

        const auto spread = [&](const char* name, MarkPtr (Axes::*make)(std::vector<std::string>, std::vector<Values>, SpreadStyle), const char* doc) {
            axes.def(name, [make](Axes& a, const py::object& data, const py::object& names, const std::string& label, const py::object& color, const py::object& colors, bool horizontal, bool points, float width, float opacity) {
                auto [keys, samples] = groups(data, names);
                return (a.*make)(std::move(keys), std::move(samples), {.label = label, .color = ink(color), .colors = inks(colors), .horizontal = horizontal, .points = points, .width = width, .opacity = opacity}); },
                     py::arg("groups"), py::kw_only(), py::arg("names") = none, py::arg("label") = "", py::arg("color") = none, py::arg("colors") = none, py::arg("horizontal") = false, py::arg("points") = false, py::arg("width") = 0.6, py::arg("opacity") = 1.0, doc);
        };
        spread("box", &Axes::box, "Median, quartiles and reach of each group: box({'PID': samples, 'MPC': samples}). points=True draws the samples too.");
        spread("violin", &Axes::violin, "The shape of each group's distribution, with its quartiles: violin({'PID': samples, 'MPC': samples}).");

        axes.def("hexbin", [](Axes& a, const py::object& x, const py::object& y, const std::string& label, const py::object& map, int across, bool log, bool bar) {
            return a.hexbin(along(a, x), values(y), {.label = label, .map = colormap(map), .across = across, .log = log, .bar = bar}); },
                 py::arg("x"), py::arg("y"), py::kw_only(), py::arg("label") = "count", py::arg("map") = none, py::arg("across") = 40, py::arg("log") = false, py::arg("bar") = true, "Where many points are: counts in hexagons, so many of them across.");

        axes.def("heatmap", [](Axes& a, const py::object& z, const py::object& x, const py::object& y, const std::string& label, const py::object& map, const py::object& r, bool smooth, bool bar, float opacity) {
            return a.heatmap(grid(z, x, y, &a), {.label = label, .map = colormap(map), .range = range(r), .smooth = smooth, .bar = bar, .opacity = opacity}); },
                 py::arg("z"), py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("map") = none, py::arg("range") = none, py::arg("smooth") = false, py::arg("bar") = true, py::arg("opacity") = 1.0,
                 "z[row, column] as colours, the first row at the lowest y. x and y are its coordinates, or (low, high).");

        axes.def("contour", [](Axes& a, const py::object& z, const py::object& x, const py::object& y, const std::string& label, const py::object& map, const py::object& r, const py::object& levels, bool fill, bool lines, bool numbers, const py::object& color, float width, bool bar, float opacity) {
            ContourStyle s{.label = label, .map = colormap(map), .range = range(r), .fill = fill, .lines = lines, .numbers = numbers, .color = ink(color), .width = width, .bar = bar, .opacity = opacity};
            if (py::isinstance(levels, py::module_::import("numbers").attr("Integral"))) s.levels = levels.cast<int>();
            else s.at = values(levels);
            return a.contour(grid(z, x, y, &a), std::move(s)); },
                 py::arg("z"), py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("map") = none, py::arg("range") = none, py::arg("levels") = 10, py::arg("fill") = true, py::arg("lines") = true, py::arg("numbers") = false, py::arg("color") = none, py::arg("width") = 1.2, py::arg("bar") = true, py::arg("opacity") = 1.0,
                 "Lines of equal z[row, column] with the colours between them. levels is about how many, or the levels themselves, with nothing filled past them; numbers writes them on the lines.");

        axes.def("table", [](Axes& a, const py::object& cells, std::vector<std::string> rows, std::vector<std::string> cols, const std::string& label, const py::object& map, const py::object& r, bool numbers, int decimals, bool bar) {
            const auto g = grid(cells);
            std::vector<std::vector<double>> z(g.rows);
            for (int j = 0; j < g.rows; ++j) {
                for (int i = 0; i < g.cols; ++i) z[j].push_back(g.at(i, j));
            }
            return a.table(std::move(rows), std::move(cols), z, {.label = label, .map = colormap(map, "blues"), .range = range(r), .numbers = numbers, .decimals = decimals, .bar = bar}); },
                 py::arg("cells"), py::arg("rows"), py::arg("columns"), py::kw_only(), py::arg("label") = "", py::arg("map") = none, py::arg("range") = none, py::arg("numbers") = true, py::arg("decimals") = 2, py::arg("bar") = false, "A table as colours: a confusion matrix, correlations. Its first row is at the top.");

        axes.def("image", [](Axes& a, const py::object& picture, const py::object& x, const py::object& y) {
            py::array p = py::array::ensure(picture);
            if (!p || p.ndim() < 2 || p.ndim() > 3 || (p.ndim() == 3 && p.shape(2) > 4)) throw py::value_error("plot: a picture is [row, column] or [row, column, 1 to 4 channels]");
            const char kind = p.dtype().kind();
            if (kind == 'b') p = p.attr("astype")("uint8").attr("__mul__")(255);
            if ((kind == 'i' || kind == 'u') && p.size() > 0 && (p.attr("min")().cast<double>() < 0 || p.attr("max")().cast<double>() > 255))
                throw py::value_error("plot: a picture is bytes, 0 to 255, or numbers from 0 to 1. heatmap() shows numbers of any range");
            if (kind == 'f') {// 0 to 1
                const auto np = py::module_::import("numpy");
                p = np.attr("round")(np.attr("clip")(p, 0, 1).attr("__mul__")(255)).attr("astype")("uint8");
            }
            const auto b = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>::ensure(p);
            if (!b) throw py::error_already_set();
            return a.image(threepp::Image(std::vector<unsigned char>(b.data(), b.data() + b.size()), static_cast<unsigned int>(b.shape(1)), static_cast<unsigned int>(b.shape(0))), range(x), range(y)); },
                 py::arg("picture"), py::arg("x") = none, py::arg("y") = none, "A picture as a camera gives it, [row, column, channel] from the top: bytes, numbers from 0 to 1, or a mask.");

        axes.def("arrows", [](Axes& a, const py::object& x, const py::object& y, const py::object& u, const py::object& v, const std::string& label, const py::object& color, const py::object& map, const py::object& r, double scale, float width) {
            return a.arrows(along(a, x), values(y), values(u), values(v), {.label = label, .color = ink(color), .map = given(map) ? std::optional(colormap(map)) : std::nullopt, .range = range(r), .scale = scale, .width = width}); },
                 py::arg("x"), py::arg("y"), py::arg("u"), py::arg("v"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("map") = none, py::arg("range") = none, py::arg("scale") = 0.0, py::arg("width") = 1.5, "An arrow (u, v) at each (x, y); map colours them by length.");

        axes.def("streamlines", [](Axes& a, const py::object& u, const py::object& v, const py::object& x, const py::object& y, const std::string& label, const py::object& color, const py::object& map, const py::object& r, double density, float width) {
            return a.streamlines(grid(u, x, y, &a), grid(v, x, y, &a), {.label = label, .color = ink(color), .map = given(map) ? std::optional(colormap(map)) : std::nullopt, .range = range(r), .width = width, .density = density}); },
                 py::arg("u"), py::arg("v"), py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("map") = none, py::arg("range") = none, py::arg("density") = 1.0, py::arg("width") = 1.5, "Lines along the field (u, v)[row, column]; map colours them by speed.");

        axes.def("spectrum", [](Axes& a, const py::object& signal, double rate, const std::string& label, const py::object& color, float width, float fill) {
            return a.spectrum(values(signal), rate, {.label = label, .color = ink(color), .width = width, .fill = fill}); },
                 py::arg("signal"), py::arg("rate"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("width") = 1.5, py::arg("fill") = 0.0, "Power against frequency (Welch), in dB. rate is in samples per second.");

        axes.def("spectrogram", [](Axes& a, const py::object& signal, double rate, const std::string& label, const py::object& map, const py::object& r, bool bar) {
            return a.spectrogram(values(signal), rate, {.label = label, .map = colormap(map, "magma"), .range = range(r), .smooth = true, .bar = bar}); },
                 py::arg("signal"), py::arg("rate"), py::kw_only(), py::arg("label") = "dB", py::arg("map") = none, py::arg("range") = none, py::arg("bar") = true, "Power against frequency and time.");

        // ---- Notes ----

        axes.def("hline", [](Axes& a, double y, const std::string& label, const py::object& color, float width, const py::object& d) { return a.hline(y, {.label = label, .color = ink(color), .width = width, .dash = dash(d)}); },
                 py::arg("y"), py::arg("label") = "", py::kw_only(), py::arg("color") = none, py::arg("width") = 1.5, py::arg("dash") = "--", "A line across, with its name at its end: a limit, a target.");
        axes.def("vline", [](Axes& a, const py::object& x, const std::string& label, const py::object& color, float width, const py::object& d) { return a.vline(number(a, x), {.label = label, .color = ink(color), .width = width, .dash = dash(d)}); },
                 py::arg("x"), py::arg("label") = "", py::kw_only(), py::arg("color") = none, py::arg("width") = 1.5, py::arg("dash") = "--", "The same upright: when something happened.");
        axes.def("hspan", [](Axes& a, double low, double high, const std::string& label, const py::object& color, float opacity) { return a.hspan(low, high, {.label = label, .color = ink(color), .opacity = opacity}); },
                 py::arg("low"), py::arg("high"), py::arg("label") = "", py::kw_only(), py::arg("color") = none, py::arg("opacity") = 1.0, "Shades a range of y.");
        axes.def("vspan", [](Axes& a, const py::object& low, const py::object& high, const std::string& label, const py::object& color, float opacity) { return a.vspan(number(a, low), number(a, high), {.label = label, .color = ink(color), .opacity = opacity}); },
                 py::arg("low"), py::arg("high"), py::arg("label") = "", py::kw_only(), py::arg("color") = none, py::arg("opacity") = 1.0, "Shades a range of x.");
        axes.def("text", [](Axes& a, const py::object& x, double y, const std::string& text, const py::object& color) { return a.text(number(a, x), y, text, {.color = ink(color), .dx = 0, .dy = 0, .arrow = false}); },
                 py::arg("x"), py::arg("y"), py::arg("text"), py::kw_only(), py::arg("color") = none, "Text with its middle at a point.");
        axes.def("note", [](Axes& a, const py::object& x, double y, const std::string& text, const py::object& color, float dx, float dy, bool arrow) { return a.note(number(a, x), y, text, {.color = ink(color), .dx = dx, .dy = dy, .arrow = arrow}); },
                 py::arg("x"), py::arg("y"), py::arg("text"), py::kw_only(), py::arg("color") = none, py::arg("dx") = 28.0, py::arg("dy") = -28.f, py::arg("arrow") = true, "Text beside a point, at the side where there is room.");

        // ---- Three dimensions ----

        axes.def("surface", [](Axes& a, const py::object& z, const py::object& x, const py::object& y, const std::string& label, const py::object& map, const py::object& r, const py::object& color, const py::object& v, int lines, int contours, bool floor, bool solid, bool bar, float opacity) {
            SurfaceStyle s{.label = label, .map = colormap(map), .range = range(r), .color = ink(color), .lines = lines, .contours = contours, .floor = floor, .solid = solid, .bar = bar, .opacity = opacity};
            if (given(v)) s.values = grid(v);
            // Coordinates in two dimensions, or uneven ones, give it any shape.
            if (given(x) && given(y)) {
                const auto np = py::module_::import("numpy");
                const py::array ax = py::array::ensure(x), ay = py::array::ensure(y);
                if (ax && ay && ax.ndim() == 2 && ay.ndim() == 2) return a.surface(grid(ax), grid(ay), grid(z), std::move(s));
            }
            return a.surface(grid(z, x, y), std::move(s)); },
                 py::arg("z"), py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("map") = none, py::arg("range") = none, py::arg("color") = none, py::arg("values") = none, py::arg("lines") = 20, py::arg("contours") = 0, py::arg("floor") = false, py::arg("solid") = false, py::arg("bar") = true, py::arg("opacity") = 1.0,
                 "z[row, column] as a lit surface. x and y are its coordinates or (low, high); as two-dimensional arrays they give it any shape. "
                 "values colours it by another quantity, contours draws lines of equal height on it, floor the same as a map under it, and solid gives it sides down to the floor: a block of land, a body of water.");

        axes.def("scatter3", [](Axes& a, const py::object& x, const py::object& y, const py::object& z, const std::string& label, const py::object& color, float size, const py::object& sizes, const py::object& v, const py::object& map, const py::object& r, const std::string& colorLabel, bool drop, float opacity) {
            return a.scatter3(values(x), values(y), values(z), {.label = label, .color = ink(color), .size = size, .sizes = values(sizes), .values = values(v), .map = colormap(map), .range = range(r), .colorLabel = colorLabel, .drop = drop, .opacity = opacity}); },
                 py::arg("x"), py::arg("y"), py::arg("z"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("size") = 9.0, py::arg("sizes") = none, py::arg("values") = none, py::arg("map") = none, py::arg("range") = none, py::arg("color_label") = "", py::arg("drop") = false, py::arg("opacity") = 1.0, "Balls in space; drop hangs each on a line from the floor.");

        axes.def("line3", [](Axes& a, const py::object& x, const py::object& y, const py::object& z, const std::string& label, const py::object& color, float width, const py::object& v, const py::object& map, const py::object& r, const std::string& colorLabel, bool shadow, float opacity) {
            return a.line3(values(x), values(y), values(z), {.label = label, .color = ink(color), .width = width, .values = values(v), .map = colormap(map), .range = range(r), .colorLabel = colorLabel, .shadow = shadow, .opacity = opacity}); },
                 py::arg("x"), py::arg("y"), py::arg("z"), py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("width") = 3.0, py::arg("values") = none, py::arg("map") = none, py::arg("range") = none, py::arg("color_label") = "", py::arg("shadow") = true, py::arg("opacity") = 1.0, "A line through space: a trajectory, with its shadow on the floor.");

        axes.def("bars3", [](Axes& a, const py::object& heights, const py::object& x, const py::object& y, const std::string& label, const py::object& color, const py::object& map, const py::object& r, float width, bool bar) {
            return a.bars3(grid(heights, x, y), {.label = label, .color = ink(color), .map = colormap(map), .range = range(r), .width = width, .bar = bar}); },
                 py::arg("heights"), py::arg("x") = none, py::arg("y") = none, py::kw_only(), py::arg("label") = "", py::arg("color") = none, py::arg("map") = none, py::arg("range") = none, py::arg("width") = 0.7, py::arg("bar") = false, "heights[row, column] as bars that stand on a floor.");

        // ---- The axes themselves ----

        chained(axes, "title", [](Axes& a, std::string t) { a.title(std::move(t)); }, py::arg("text"));
        chained(axes, "x_label", [](Axes& a, std::string t) { a.xLabel(std::move(t)); }, py::arg("text"), "Text may have x^{2} and x_{i} in it.");
        chained(axes, "y_label", [](Axes& a, std::string t) { a.yLabel(std::move(t)); }, py::arg("text"));
        chained(axes, "z_label", [](Axes& a, std::string t) { a.zLabel(std::move(t)); }, py::arg("text"));
        chained(axes, "x_limits", [](Axes& a, py::object from, py::object to) { const double lo = number(a, from), hi = number(a, to); a.xLimits(lo, hi); }, py::arg("start"), py::arg("stop"), "Without them they follow the data.");
        chained(axes, "y_limits", [](Axes& a, double from, double to) { a.yLimits(from, to); }, py::arg("start"), py::arg("stop"), "High before low turns the axis round.");
        chained(axes, "z_limits", [](Axes& a, double from, double to) { a.zLimits(from, to); }, py::arg("start"), py::arg("stop"));
        chained(axes, "auto_limits", [](Axes& a) { a.autoLimits(); });
        chained(axes, "x_log", [](Axes& a, bool on) { a.xLog(on); }, py::arg("on") = true);
        chained(axes, "y_log", [](Axes& a, bool on) { a.yLog(on); }, py::arg("on") = true);
        chained(axes, "x_time", [](Axes& a, bool on) { a.xTime(on); }, py::arg("on") = true, "x is in seconds since 1970 (UTC). Dates do this by themselves.");
        chained(axes, "window", [](Axes& a, double units) { a.window(units); }, py::arg("units"), "Show the last `units` of x and let go of what is older: a live plot.");
        chained(axes, "equal", [](Axes& a, bool on) { a.equal(on); }, py::arg("on") = true, "One unit of x as long as one of y.");
        chained(axes, "polar", [](Axes& a, bool compass) { a.polar(compass); }, py::arg("compass") = false, "x is an angle in radians and y the distance from the middle. With compass, zero is up and angles go clockwise.");
        chained(axes, "x_ticks", [](Axes& a, std::vector<std::pair<double, std::string>> t) { a.xTicks(std::move(t)); }, py::arg("ticks"), "[(where, text), ...]");
        chained(axes, "y_ticks", [](Axes& a, std::vector<std::pair<double, std::string>> t) { a.yTicks(std::move(t)); }, py::arg("ticks"));
        chained(axes, "x_format", [](Axes& a, std::string f) { a.xFormat(f); }, py::arg("format"), "How numbers are written, as '%.1f s'.");
        chained(axes, "y_format", [](Axes& a, std::string f) { a.yFormat(f); }, py::arg("format"));
        chained(axes, "z_format", [](Axes& a, std::string f) { a.zFormat(f); }, py::arg("format"));
        chained(axes, "legend", [](Axes& a, py::object where) { a.legend(legend(where)); }, py::arg("where"), "'top', 'ends' (each name where its line ends), 'right', 'inside' or None.");
        chained(axes, "grid", [](Axes& a, bool on) { a.grid(on); }, py::arg("on"));
        chained(axes, "bare", [](Axes& a, bool on) { a.bare(on); }, py::arg("on") = true, "Without axes, ticks and grid.");
        chained(axes, "view", [](Axes& a, double azimuth, double elevation, double zoom) { a.view(azimuth, elevation, zoom); }, py::arg("azimuth"), py::arg("elevation"), py::arg("zoom") = 1.0, "Where three dimensions are seen from, in degrees.");
        chained(axes, "proportions", [](Axes& a, double x, double y, double z) { a.proportions(x, y, z); }, py::arg("x"), py::arg("y"), py::arg("z"), "The sides of the box of three dimensions.");
        axes.def("remove", &Axes::remove, py::arg("mark"))
                .def("clear", &Axes::clear)
                .def_property_readonly("marks", [](const Axes& a) { return a.marks(); })
                .def_property_readonly("x_range", [](const Axes& a) { return a.xLimits(); }, "The limits of x as last drawn.")
                .def_property_readonly("y_range", [](const Axes& a) { return a.yLimits(); }, "The limits of y as last drawn.")
                .def("object", &Axes::object, "What is in axes of three dimensions as meshes for a scene, where they are lit, cast shadows and can be path traced. The floor is 1 wide, y is up.");

        // ---- Figure ----

        auto figure = py::class_<Figure, Axes>(m, "Figure",
                                               "A figure. It is a grid of axes, fig[row, col], which grows as you ask for them, and is itself the first of them:\n\n"
                                               "    fig = plt.Figure('Step response', x_label='time [s]')\n"
                                               "    fig.line(t, y, label='measured')\n"
                                               "    fig[0, 1].histogram(errors)\n"
                                               "    fig.save('step.png')    # or .svg, .pdf\n"
                                               "    fig.show()              # a window to zoom, pan and read values in\n\n"
                                               "In a notebook, a figure at the end of a cell shows itself.");
        figure.def(py::init([](const std::string& title, const std::string& subtitle, const std::string& caption, const std::pair<float, float>& size, const py::object& t, const std::string& xLabel, const std::string& yLabel) {
                       FigureOptions o{.title = title, .subtitle = subtitle, .caption = caption, .width = size.first, .height = size.second};
                       if (given(t)) o.theme = theme(t);
                       Figure f(std::move(o));
                       f.xLabel(xLabel).yLabel(yLabel);
                       return f;
                   }),
                   py::arg("title") = "", py::kw_only(), py::arg("subtitle") = "", py::arg("caption") = "", py::arg("size") = std::pair{800.f, 500.f}, py::arg("theme") = none, py::arg("x_label") = "", py::arg("y_label") = "");
        figure.def("__getitem__", [](const Figure& f, const py::object& index) {
            int rows = 1, cols = 1;
            for (const auto& a : f.cells()) {
                rows = std::max(rows, a[0] + a[2]);
                cols = std::max(cols, a[1] + a[3]);
            }
            if (!py::isinstance<py::tuple>(index)) return f(0, span(index, cols).first);
            const auto at = index.cast<py::tuple>();
            if (at.size() != 2) throw py::index_error("plot: cells are fig[row, col]");
            const auto [row, down] = span(at[0], rows);
            const auto [col, across] = span(at[1], cols);
            return f.cell(row, col, down, across);
        });
        chained(figure, "title", [](Figure& f, std::string t) { f.title(std::move(t)); }, py::arg("text"));
        chained(figure, "subtitle", [](Figure& f, std::string t) { f.subtitle(std::move(t)); }, py::arg("text"));
        chained(figure, "caption", [](Figure& f, std::string t) { f.caption(std::move(t)); }, py::arg("text"), "Small, at the bottom: where the data is from.");
        chained(figure, "theme", [](Figure& f, py::object t) { f.theme(theme(t)); }, py::arg("theme"), "'dark', 'light', 'paper', 'neon' or a Theme.");
        chained(figure, "size", [](Figure& f, float w, float h) { f.size(w, h); }, py::arg("width"), py::arg("height"));
        chained(figure, "columns", [](Figure& f, std::vector<float> s) { f.columns(std::move(s)); }, py::arg("shares"), "How the columns share the width: [2, 1] is two thirds and one.");
        chained(figure, "rows", [](Figure& f, std::vector<float> s) { f.rows(std::move(s)); }, py::arg("shares"));
        chained(figure, "link_x", [](Figure& f, bool on) { f.linkX(on); }, py::arg("on") = true, "All axes have one range of x, zoomed and panned together.");
        chained(figure, "link_y", [](Figure& f, bool on) { f.linkY(on); }, py::arg("on") = true);
        figure
                .def_property_readonly("width", &Figure::width)
                .def_property_readonly("height", &Figure::height)
                .def("save", [](const Figure& f, const std::filesystem::path& path, float scale) { f.save(path, scale); }, py::arg("path"), py::arg("scale") = 2.0, py::call_guard<py::gil_scoped_release>(), "Write a .png with `scale` pixels to a unit, or an .svg or .pdf, which are sharp at any size.")
                .def("png", [](const Figure& f, float scale) { const auto b = f.png(scale); return py::bytes(reinterpret_cast<const char*>(b.data()), b.size()); }, py::arg("scale") = 2.0)
                .def("svg", [](const Figure& f) { return f.svg(); })
                .def("pdf", [](const Figure& f) { return bytes(f.pdf()); })
                .def("pixels", [](const Figure& f, float scale) {
                    int w, h;
                    const auto rgba = f.pixels(w, h, scale);
                    py::array_t<unsigned char> out({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), py::ssize_t{4}});
                    std::copy(rgba.begin(), rgba.end(), out.mutable_data());
                    return out;
                }, py::arg("scale") = 2.0, "RGBA [row, column, 4].")
                .def("show", [](const Figure& f) {
                    Window window(f);
                    while (window.update()) {
                        if (PyErr_CheckSignals() != 0) throw py::error_already_set();
                    }
                }, "Open a window with it, until that is closed. Window is one that stays open while your program goes on.")
                .def("_repr_mimebundle_", [](const Figure& f, const py::kwargs&) {
                    const auto b = f.png(2);
                    py::dict data, size, meta;
                    data["image/png"] = py::bytes(reinterpret_cast<const char*>(b.data()), b.size());
                    size["width"] = f.width();
                    size["height"] = f.height();
                    meta["image/png"] = size;
                    return py::make_tuple(data, meta);
                });

        py::class_<Window>(m, "Window",
                           "A window with a figure in it, for a program that goes on meanwhile:\n\n"
                           "    window = plt.Window(fig)\n"
                           "    while window.update():\n"
                           "        line.add(t, measure())")
                .def(py::init<const Figure&, const std::string&>(), py::arg("figure"), py::arg("title") = "")
                .def("update", &Window::update, "Draw a frame. False once it is closed.")
                .def_property_readonly("ui", &Window::ui, py::return_value_policy::reference_internal, "Its interface, to add buttons and sliders to.")
                .def_property_readonly("canvas", &Window::canvas, py::return_value_policy::reference_internal);

        py::class_<View, threepp::ui::Element, std::shared_ptr<View>>(
                m, "View",
                "A figure as part of an interface: ui.add(plt.View(fig)). The wheel zooms (over an axis, along it alone), a drag moves or turns, a drag with "
                "Shift zooms to a box, a double click goes back; a name in the legend hides what it names, and the right mouse button saves. "
                "A figure without a theme takes the colours of the interface.")
                .def(py::init<Figure>(), py::arg("figure"))
                .def_property_readonly("figure", [](const View& v) { return v.figure(); });
    }

}// namespace threepp_py
