// Text + 2D vector overlay: fonts (FontLoader/Font), flat & extruded text
// (Text2D/Text3D, both Meshes), world-anchored billboard labels (TextSprite),
// text on the screen (TextOverlay), and SVG -> flat fill and stroke meshes
// (SVGLoader). FontLoader.default_font() ships an embedded font, so text needs no
// asset. Line plots (Plot, PlotOverlay) are built from the same pieces.
#include "bindings.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/constants.hpp"
#include "threepp/extras/core/Font.hpp"
#include "threepp/geometries/ShapeGeometry.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/loaders/SVGLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Plot.hpp"
#include "threepp/objects/Text.hpp"
#include "threepp/objects/TextOverlay.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/renderers/GLRenderer.hpp"

#include <optional>
#include <span>

using namespace threepp;

namespace threepp_py {

    static Plot::Options plot_options(const std::string& title, const std::string& xLabel, const std::string& yLabel,
                                      double window, bool legendValues, float width, float height, const std::string& theme,
                                      float textHeight, float lineWidth, bool xTickLabels) {
        if (theme != "dark" && theme != "light") throw py::value_error("Plot theme: 'dark' or 'light'");
        return {.title = title,
                .xLabel = xLabel,
                .yLabel = yLabel,
                .window = window,
                .legendValues = legendValues,
                .xTickLabels = xTickLabels,
                .width = width,
                .height = height,
                .theme = theme == "dark" ? Plot::Theme::dark() : Plot::Theme::light(),
                .textHeight = textHeight,
                .lineWidth = lineWidth};
    }


    // Turn parsed SVG paths into a Group of flat meshes (z=0), in document order: per
    // element its fill, then one mesh per stroked sub-path, each named after the
    // element's id. Shapes that overlap share a depth, so the SVG's painter's order is
    // carried by renderOrder with depth writes off. The group is y-flipped so SVG's
    // y-down coordinates come out upright in the scene.
    static std::shared_ptr<Group> svg_to_group(const std::vector<SVGLoader::SVGData>& datas, unsigned int curveSegments) {
        auto group = Group::create();
        int order = 0;
        const auto add = [&](const std::shared_ptr<BufferGeometry>& geom, const std::string& paint, float opacity, const std::string& id) {
            auto mat = MeshBasicMaterial::create();
            mat->side = Side::Double;
            mat->color.setStyle(paint);
            mat->opacity = opacity;
            mat->transparent = true;// one render list, so renderOrder alone decides
            mat->depthWrite = false;
            auto mesh = Mesh::create(geom, mat);
            mesh->name = id;
            mesh->renderOrder = order++;
            group->add(mesh);
        };
        const auto painted = [](const std::optional<std::string>& paint) {
            return paint && !paint->empty() && *paint != "none";
        };
        for (const auto& d : datas) {
            const auto& style = d.style;
            if (painted(style.fill)) {
                auto shapes = SVGLoader::createShapes(d);
                if (!shapes.empty()) add(ShapeGeometry::create(shapes, curveSegments), *style.fill, style.fillOpacity * style.opacity, style.id);
            }
            if (painted(style.stroke) && style.strokeWidth > 0) {
                for (const auto& subPath : d.path.subPaths) {
                    if (auto geom = SVGLoader::pointsToStroke(subPath->getPoints(curveSegments), style)) {
                        add(geom, *style.stroke, style.strokeOpacity * style.opacity, style.id);
                    }
                }
            }
        }
        group->scale.y = -1;
        return group;
    }

    void init_text(py::module_& m) {

        // ---- Font / FontLoader ----------------------------------------------
        py::class_<Font>(m, "Font")
                .def_readonly("family_name", &Font::familyName)
                // Metrics, scaled to a text size (the `size` Text2D/Text3D take), so
                // text can be aligned before it is built: right-aligned x is
                // x - advance(text, size); the baseline sits ascender(size) below
                // the top of the line box.
                .def("advance", &Font::advance, py::arg("text"), py::arg("size") = 1.f,
                     "Width of `text` at `size`, exactly as Text2D lays it out (widest line).")
                .def("ascender", [](const Font& f, float size) {
                    return f.resolution > 0 ? static_cast<float>(f.ascender) * size / static_cast<float>(f.resolution) : 0.f;
                }, py::arg("size") = 1.f, "Height above the baseline at `size` (positive).")
                .def("descender", [](const Font& f, float size) {
                    return f.resolution > 0 ? static_cast<float>(f.descender) * size / static_cast<float>(f.resolution) : 0.f;
                }, py::arg("size") = 1.f, "Depth below the baseline at `size` (negative).")
                .def("__repr__", [](const Font& f) { return "<threepp.Font '" + f.familyName + "'>"; });

        py::class_<FontLoader>(m, "FontLoader")
                .def(py::init<>())
                .def("default_font", &FontLoader::defaultFont,
                     "The built-in embedded font (no file needed).")
                .def("load", [](FontLoader& l, const std::filesystem::path& path) -> py::object {
                    auto f = l.load(path);
                    return f ? py::cast(*f) : py::none();
                }, py::arg("path"), "Load a typeface (.json) or TrueType (.ttf) font; None on failure.");

        // ---- Text2D (flat filled text, a Mesh) ------------------------------
        py::class_<Text2D, Mesh, std::shared_ptr<Text2D>>(m, "Text2D")
                .def(py::init([](const Font& font, const std::string& text, float size,
                                 unsigned int curve_segments, const py::object& matObj) {
                    TextGeometry::Options opts(font, size, curve_segments);
                    auto mat = as_material(matObj);
                    if (!mat) mat = MeshBasicMaterial::create();
                    return Text2D::create(opts, text, mat);
                }),
                     py::arg("font"), py::arg("text") = "", py::arg("size") = 1.0f,
                     py::arg("curve_segments") = 3, py::arg("material") = py::none())
                .def("set_text", [](Text2D& t, const std::string& s) { t.setText(s); }, py::arg("text"))
                .def("set_color", [](Text2D& t, const Color& c) { t.setColor(c); }, py::arg("color"));

        // ---- Text3D (extruded 3D text, a Mesh) ------------------------------
        py::class_<Text3D, Mesh, std::shared_ptr<Text3D>>(m, "Text3D")
                .def(py::init([](const Font& font, const std::string& text, float size,
                                 float height, bool bevel, const py::object& matObj) {
                    ExtrudeTextGeometry::Options opts(font, size, height);
                    // The C++ defaults (bevelThickness=10, bevelSize=8) are sized for
                    // three.js' ~100-unit text; scale them to `size` so a size=1 glyph
                    // gets a subtle bevel instead of an 8x blob.
                    opts.bevelEnabled = bevel;
                    opts.bevelThickness = size * 0.03f;
                    opts.bevelSize = size * 0.02f;
                    auto mat = as_material(matObj);
                    if (!mat) mat = MeshBasicMaterial::create();
                    return Text3D::create(opts, text, mat);
                }),
                     py::arg("font"), py::arg("text") = "", py::arg("size") = 1.0f,
                     py::arg("height") = 0.2f, py::arg("bevel") = false, py::arg("material") = py::none())
                .def("set_color", [](Text3D& t, const Color& c) { t.setColor(c); }, py::arg("color"));

        // ---- TextSprite (billboard label that always faces the camera) ------
        py::enum_<TextSprite::HorizontalAlignment>(m, "HorizontalAlignment")
                .value("Left", TextSprite::HorizontalAlignment::Left)
                .value("Center", TextSprite::HorizontalAlignment::Center)
                .value("Right", TextSprite::HorizontalAlignment::Right);
        py::enum_<TextSprite::VerticalAlignment>(m, "VerticalAlignment")
                .value("Above", TextSprite::VerticalAlignment::Above)
                .value("Center", TextSprite::VerticalAlignment::Center)
                .value("Below", TextSprite::VerticalAlignment::Below);

        // What a TextSprite's world_scale is the height of.
        py::enum_<TextBox>(m, "TextBox")
                .value("Ink", TextBox::Ink, "The string's own ink: the glyph size depends on the string.")
                .value("Line", TextBox::Line, "One line of the font, ascender to descender: the same glyph size and baseline for every string.");

        py::class_<TextSprite, Sprite, std::shared_ptr<TextSprite>>(m, "TextSprite")
                .def(py::init([](const Font& font, const py::object& world_scale, TextBox box) {
                    std::optional<float> ws;
                    if (!world_scale.is_none()) ws = world_scale.cast<float>();
                    return TextSprite::create(font, ws, box);
                }), py::arg("font"), py::arg("world_scale") = py::none(), py::arg("box") = TextBox::Ink,
                     "world_scale is the sprite's height. With box=TextBox.Ink (the default) that is the height "
                     "of the string's own ink, so capitals come out larger than a string with a descender. With "
                     "box=TextBox.Line it is the height of one line of the font, the same for every string: the "
                     "baseline lies -descender / (ascender - descender) of world_scale above the bottom edge "
                     "(Font.ascender, Font.descender).")
                .def("set_text", [](TextSprite& t, const std::string& s) { t.setText(s); }, py::arg("text"))
                .def("set_color", [](TextSprite& t, const Color& c) { t.setColor(c); }, py::arg("color"))
                .def("set_world_scale", [](TextSprite& t, float s) { t.setWorldScale(s); }, py::arg("scale"))
                .def("set_text_box", [](TextSprite& t, TextBox b) { t.setTextBox(b); }, py::arg("box"),
                     "What world_scale is the height of: the string's ink, or a line of the font.")
                .def("get_text_box", [](const TextSprite& t) { return t.getTextBox(); })
                .def("set_raster_rows", [](TextSprite& t, int rows) { t.setRasterRows(rows); }, py::arg("rows"),
                     "Rows of the glyph atlas per line. Equal to world_scale in a camera with one unit per "
                     "pixel, the glyphs are sharp; 0 returns to the default.")
                .def("set_horizontal_alignment", [](TextSprite& t, TextSprite::HorizontalAlignment a) { t.setHorizontalAlignment(a); }, py::arg("alignment"))
                .def("set_vertical_alignment", [](TextSprite& t, TextSprite::VerticalAlignment a) { t.setVerticalAlignment(a); }, py::arg("alignment"))
                .def("get_text", [](const TextSprite& t) { return t.getText(); });

        // ---- TextOverlay (text on the screen) --------------------------------
        py::enum_<TextOverlay::Place>(m, "TextPlace", "Where in the window a TextOverlay label goes.")
                .value("TopLeft", TextOverlay::Place::TopLeft)
                .value("Top", TextOverlay::Place::Top)
                .value("TopRight", TextOverlay::Place::TopRight)
                .value("Left", TextOverlay::Place::Left)
                .value("Center", TextOverlay::Place::Center)
                .value("Right", TextOverlay::Place::Right)
                .value("BottomLeft", TextOverlay::Place::BottomLeft)
                .value("Bottom", TextOverlay::Place::Bottom)
                .value("BottomRight", TextOverlay::Place::BottomRight);

        py::class_<TextOverlay, Object3D, std::shared_ptr<TextOverlay>>(
                m, "TextOverlay",
                "Text on the screen, in front of the 3D scene it is added to:\n\n"
                "    text = tp.TextOverlay()\n"
                "    scene.add(text)\n"
                "    speed = text.add_text('Speed 0 km/h')\n"
                "    text.add_text('Paused', tp.TextPlace.Center, size=48, color=0xffff00)\n"
                "    # whenever it changes\n"
                "    speed.set_text('Speed 12 km/h')\n\n"
                "Both renderers draw it with the scene, at the same place whatever the window's size and in the "
                "colours given. Labels that share a place are lines below one another, in the order added; a hidden "
                "label takes no room. Its own position, rotation and scale have no effect.")
                .def(py::init([](const std::optional<Font>& font, const std::optional<float>& scale) {
                         return TextOverlay::create(font, scale);
                     }),
                     py::arg("font") = py::none(), py::arg("scale") = py::none(),
                     "font: None is the built-in one. scale multiplies the sizes and the margin; None takes the "
                     "display's content scale. Give 1 where the picture must not depend on the machine, as in a film.")
                .def("add_text", &TextOverlay::addText, py::arg("text"), py::arg("place") = TextOverlay::Place::TopLeft,
                     py::arg("size") = 20.f, py::arg_v("color", Color(0xffffff), "0xffffff"),
                     "A new label, size pixels from one line to the next. Change it with set_text, set_color and "
                     "visible; take it away with remove(label).")
                .def_property_readonly("pixel_scale", &TextOverlay::pixelScale, "What multiplies the sizes in here.")
                .def_readwrite("margin", &TextOverlay::margin, "Pixels to the window's edges, before scale.");

        // ---- Plot + PlotOverlay (flat line plots) -----------------------------
        using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
        const auto span = [](const Array& a) { return std::span<const double>(a.data(), static_cast<size_t>(a.size())); };

        auto plot = py::class_<Plot, Object3D, std::shared_ptr<Plot>>(
                m, "Plot",
                "A line plot made of flat meshes and text, drawn by both renderers: grid, ticks, axis labels, "
                "legend and any number of series. Its units are screen pixels from the lower-left corner of its "
                "box; PlotOverlay puts plots in the corners of a window. It rebuilds itself when rendered.");

        py::class_<Plot::Series, std::shared_ptr<Plot::Series>>(plot, "Series", "One line of a Plot, from Plot.add_series.")
                .def("add", &Plot::Series::add, py::arg("x"), py::arg("y"),
                     "Append a sample. A non-finite y leaves a gap. In a window plot, an x below the last one starts over.")
                .def("set", [span](Plot::Series& s, const Array& ys) { s.set(span(ys)); }, py::arg("ys"),
                     "Replace the samples with ys against 0, 1, 2, ...")
                .def("set", [span](Plot::Series& s, const Array& xs, const Array& ys) {
                    if (xs.size() != ys.size()) throw py::value_error("Series.set: xs and ys differ in length");
                    s.set(span(xs), span(ys));
                }, py::arg("xs"), py::arg("ys"), "Replace the samples with ys against xs.")
                .def("clear", &Plot::Series::clear)
                .def("__len__", &Plot::Series::size)
                .def_property_readonly("name", [](const Plot::Series& s) { return s.name(); });

        plot.def(py::init([](const std::string& title, const std::string& xLabel, const std::string& yLabel, double window,
                             bool legendValues, float width, float height, const std::string& theme, float textHeight,
                             float lineWidth, float scale, bool xTickLabels) {
                     auto options = plot_options(title, xLabel, yLabel, window, legendValues, width, height, theme, textHeight, lineWidth, xTickLabels);
                     options.scale = scale;
                     return Plot::create(options);
                 }),
                 py::arg("title") = "", py::arg("x_label") = "", py::arg("y_label") = "", py::arg("window") = 0.0,
                 py::arg("legend_values") = false, py::arg("width") = 420.f, py::arg("height") = 240.f,
                 py::arg("theme") = "dark", py::arg("text_height") = 15.f, py::arg("line_width") = 2.f, py::arg("scale") = 1.f,
                 py::arg("x_tick_labels") = true,
                 "window > 0 shows the last `window` units of x and drops older samples. legend_values puts each "
                 "series' newest y beside its name. theme: 'dark' or 'light'.")
                .def("add_series", &Plot::addSeries, py::arg("name") = "", py::arg("color") = py::none(),
                     "A new line. Without a color it takes the theme's next one.")
                .def_property_readonly("series", [](const Plot& p) { return p.series(); })
                .def("set_x_limits", &Plot::setXLimits, py::arg("min"), py::arg("max"))
                .def("set_y_limits", &Plot::setYLimits, py::arg("min"), py::arg("max"))
                .def("auto_x_limits", &Plot::autoXLimits)
                .def("auto_y_limits", &Plot::autoYLimits)
                .def("x_limits", &Plot::xLimits, "The x range of the drawing as last built.")
                .def("y_limits", &Plot::yLimits, "The y range of the drawing as last built.")
                .def("set_size", &Plot::setSize, py::arg("width"), py::arg("height"), "The size of the box, before scale.")
                .def_property_readonly("width", &Plot::width)
                .def_property_readonly("height", &Plot::height)
                .def("update", &Plot::update, "Rebuild the drawing now. Rendering does this.");

        py::enum_<PlotOverlay::Corner>(m, "PlotCorner")
                .value("TopLeft", PlotOverlay::Corner::TopLeft)
                .value("TopRight", PlotOverlay::Corner::TopRight)
                .value("BottomLeft", PlotOverlay::Corner::BottomLeft)
                .value("BottomRight", PlotOverlay::Corner::BottomRight);

        // render() takes a GLRenderer here; init_vulkan adds the VulkanRenderer overload.
        py::class_<PlotOverlay>(m, "PlotOverlay",
                                "Plots in the corners of a window, drawn over what is already in the frame:\n\n"
                                "    plots = tp.PlotOverlay()\n"
                                "    angle = plots.add(title='Angle', window=10).add_series('angle')\n"
                                "    # each frame\n"
                                "    renderer.render(scene, camera)\n"
                                "    angle.add(t, value)\n"
                                "    plots.render(renderer)")
                .def(py::init([](const std::optional<float>& scale) { return std::make_unique<PlotOverlay>(scale); }),
                     py::arg("scale") = py::none(), "scale sizes every plot; None takes the display's content scale.")
                .def("add", [](PlotOverlay& o, PlotOverlay::Corner corner, const std::string& title, const std::string& xLabel,
                               const std::string& yLabel, double window, bool legendValues, float width, float height,
                               const std::string& theme, float textHeight, float lineWidth, bool xTickLabels) {
                    return o.add(plot_options(title, xLabel, yLabel, window, legendValues, width, height, theme, textHeight, lineWidth, xTickLabels), corner);
                },
                     py::arg("corner") = PlotOverlay::Corner::TopRight, py::arg("title") = "", py::arg("x_label") = "",
                     py::arg("y_label") = "", py::arg("window") = 0.0, py::arg("legend_values") = false,
                     py::arg("width") = 420.f, py::arg("height") = 240.f, py::arg("theme") = "dark",
                     py::arg("text_height") = 15.f, py::arg("line_width") = 2.f, py::arg("x_tick_labels") = true,
                     "A new Plot in `corner`; plots that share a corner stack away from it. Arguments as for Plot.")
                .def("remove", &PlotOverlay::remove, py::arg("plot"))
                .def_property_readonly("scale", &PlotOverlay::scale)
                .def_readwrite("margin", &PlotOverlay::margin)
                .def("render", [](PlotOverlay& o, GLRenderer& renderer) { o.render(renderer); }, py::arg("renderer"),
                     "Draw the plots. Call each frame, after the scene has been rendered.");

        // ---- SVGLoader (SVG -> Group of fill and stroke meshes) ---------------
        py::class_<SVGLoader>(m, "SVGLoader")
                .def(py::init<>())
                .def("load", [](SVGLoader& l, const std::filesystem::path& path, unsigned int curveSegments) { return svg_to_group(l.load(path), curveSegments); },
                     py::arg("path"), py::arg("curve_segments") = 12,
                     "Load an .svg file as a Group of flat meshes: fills and strokes in document order "
                     "(render_order), each named after its element's id. curve_segments: points per curve.")
                .def("parse", [](SVGLoader& l, const std::string& text, unsigned int curveSegments) { return svg_to_group(l.parse(text), curveSegments); },
                     py::arg("text"), py::arg("curve_segments") = 12,
                     "Parse SVG XML into a Group of flat meshes: fills and strokes in document order "
                     "(render_order), each named after its element's id. curve_segments: points per curve.");
    }

}// namespace threepp_py
