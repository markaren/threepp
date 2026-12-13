
#ifndef THREEPP_PLOT_HPP
#define THREEPP_PLOT_HPP

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/extras/core/Font.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/scenes/Scene.hpp"

#include <array>
#include <cstddef>
#include <deque>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace threepp {

    class Renderer;

    // A line plot made of flat meshes and text sprites, so both renderers draw
    // it: grid, ticks, axis labels, a legend and any number of series.
    //
    // Its units are screen pixels, with the origin at the lower-left corner of
    // the plot's box, so it is drawn by an orthographic camera with one unit per
    // pixel; PlotOverlay is that camera. The drawing is rebuilt when the scene's
    // world matrices are updated, which render() does, so a live plot needs
    // nothing but new samples.
    class Plot: public Object3D {

    public:
        struct Theme {
            Color background;
            float backgroundOpacity{1};
            Color text; // title and legend
            Color muted;// tick and axis labels
            Color grid;
            Color axis;               // the baseline and the zero line
            std::vector<Color> series;// given to new series in this order

            static Theme dark();
            static Theme light();
        };

        struct Options {
            std::string title;
            std::string xLabel;
            std::string yLabel;
            double window = 0;        // > 0: show the last `window` units of x and drop older samples
            bool legendValues = false;// each series' newest y beside its name
            bool xTickLabels = true;  // off for the upper plots of a stack that share an x axis
            float width = 420;        // of the whole box, labels included
            float height = 240;
            Theme theme = Theme::dark();
            float textHeight = 15;// one line of text
            float lineWidth = 2;
            float scale = 1;      // multiplies width, height, textHeight and lineWidth
            float textDensity = 1;// glyph texels per unit, above 1 where a unit is several pixels
            std::optional<Font> font;// the built-in font if empty
        };

        // One line of a plot, from Plot::addSeries.
        class Series {

        public:
            // Appends a sample. A non-finite y leaves a gap in the line. In a
            // window plot, an x below the last one starts the series over.
            void add(double x, double y);

            // Replaces the samples with ys against xs.
            template<class Xs, class Ys>
            void set(const Xs& xs, const Ys& ys) {
                clear();
                auto x = std::begin(xs);
                auto y = std::begin(ys);
                for (; x != std::end(xs) && y != std::end(ys); ++x, ++y) {
                    add(static_cast<double>(*x), static_cast<double>(*y));
                }
            }

            // Replaces the samples with ys against 0, 1, 2, ...
            template<class Ys>
            void set(const Ys& ys) {
                clear();
                double x = 0;
                for (const auto& y : ys) add(x++, static_cast<double>(y));
            }

            void clear();

            [[nodiscard]] std::size_t size() const { return points_.size(); }

            [[nodiscard]] const std::string& name() const { return name_; }

            [[nodiscard]] const Color& color() const { return color_; }

        private:
            Series(std::string name, const Color& color, double window);

            std::string name_;
            Color color_;
            double window_;
            std::deque<std::pair<double, double>> points_;
            bool ordered_ = true;// x never decreased
            std::size_t version_ = 0;

            friend class Plot;
        };

        // What a plot is drawn on, in its own units: the origin is the lower left
        // corner of its box and y points up. As an object of a scene it draws on
        // meshes and sprites by itself; ui::Plot puts it into an interface.
        class Surface {

        public:
            enum class Rule { Grid,
                              Axis };

            // A line of text measured for the plot, which may then leave it out.
            struct Label {
                std::size_t id;
                float width, height;
            };

            virtual ~Surface() = default;

            // `muted` is the ink of ticks and axis labels, the other that of the
            // title and the legend.
            virtual Label label(const std::string& text, bool muted) = 0;
            // With the lower left corner of what is seen at (x, y). `turned` reads upwards.
            virtual void place(const Label& label, float x, float y, bool turned) = 0;

            virtual void background(float width, float height, float radius) = 0;
            virtual void rule(Rule kind, float x0, float y0, float x1, float y1) = 0;
            // In the colour of series()[series]: its mark in the legend, its line,
            // and the dot on its newest sample.
            virtual void key(std::size_t series, float x0, float y0, float x1, float y1) = 0;
            virtual void line(std::size_t series, const std::vector<Vector2>& points, float width) = 0;
            virtual void dot(std::size_t series, const Vector2& at, float radius) = 0;
        };

        explicit Plot(const Options& options);

        static std::shared_ptr<Plot> create(const Options& options);

        static std::shared_ptr<Plot> create();

        // A new line. Without a colour it takes the theme's next one.
        std::shared_ptr<Series> addSeries(const std::string& name = {}, const std::optional<Color>& color = {});

        [[nodiscard]] const std::vector<std::shared_ptr<Series>>& series() const;

        // A fixed axis range. Until one is set, the range follows the samples.
        void setXLimits(double min, double max);

        void setYLimits(double min, double max);

        void autoXLimits();

        void autoYLimits();

        // The ranges of the drawing as last built.
        [[nodiscard]] std::pair<double, double> xLimits() const;

        [[nodiscard]] std::pair<double, double> yLimits() const;

        // The room the y labels need left of the plot area, in units.
        [[nodiscard]] float yLabelSpace() const;

        // Room to leave there at least. The same value in every plot of a stack
        // lines their axes up, as PlotOverlay does.
        void setMinYLabelSpace(float units);

        // The size of the box, before options.scale.
        void setSize(float width, float height);

        // The size of the box in units, options.scale applied.
        [[nodiscard]] float width() const;

        [[nodiscard]] float height() const;

        // Rebuilds the drawing if a sample or a setting changed. Rendering does this.
        void update();

        // Draws the plot on `surface`, with the size, texts and scale of `as`:
        // options(), changed to suit the place.
        void draw(Surface& surface, const Options& as);

        [[nodiscard]] const Options& options() const;

        // Changes whenever the plot would be drawn differently.
        [[nodiscard]] std::size_t version() const;

        void updateMatrixWorld(bool force = false) override;

        [[nodiscard]] const std::string& type() const override;

        // A clone has its own copy of the samples.
        void copy(const Object3D& source, bool recursive = true) override;

        [[nodiscard]] bool isOwnPart(const Object3D& child) const override;

        ~Plot() override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

    // Plots in the corners of a window, drawn over what is already in the frame.
    //
    //     PlotOverlay plots;
    //     auto plot = plots.add({.title = "Angle", .window = 10});
    //     auto angle = plot->addSeries("angle");
    //     canvas.animate([&] {
    //         renderer.render(scene, camera);
    //         angle->add(time, value);
    //         plots.render(renderer);
    //     });
    class PlotOverlay {

    public:
        enum class Corner {
            TopLeft,
            TopRight,
            BottomLeft,
            BottomRight
        };

        // `scale` sizes every plot and the margins. Empty takes the display's
        // content scale.
        explicit PlotOverlay(const std::optional<float>& scale = {});

        // A new plot in `corner`; plots that share a corner stack away from it in
        // the order added, their plot areas starting on one line. options.scale and options.textDensity are the
        // overlay's.
        std::shared_ptr<Plot> add(Plot::Options options, Corner corner = Corner::TopRight);

        void remove(const Plot& plot);

        // What multiplies the sizes of the plots in here.
        [[nodiscard]] float scale() const { return scale_; }

        // Draws the plots. Call it each frame, after the scene has been rendered.
        // With nothing else in the window, clear the renderer first.
        void render(Renderer& renderer);

        float margin = 12;// to the window edges and between plots, before scale

    private:
        float scale_{1};
        float textDensity_{1};
        std::shared_ptr<Scene> scene_;
        OrthographicCamera camera_;
        std::vector<std::pair<std::shared_ptr<Plot>, Corner>> plots_;
    };

}// namespace threepp

#endif//THREEPP_PLOT_HPP
