// The elements an application's interface is made of.
//
// A widget's onChange handler hears what the user does, not what the program
// sets. bind() ties a widget to a value instead: it shows the value as it is
// every frame, and writes to it what the user chooses. The value is a variable,
// which has to outlive the widget, or a pair of functions that get and set it.

#ifndef THREEPP_UI_WIDGETS_HPP
#define THREEPP_UI_WIDGETS_HPP

#include "threepp/objects/Plot.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/ui/Binding.hpp"
#include "threepp/ui/Element.hpp"
#include "threepp/ui/Svg.hpp"
#include "threepp/ui/TextInput.hpp"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace threepp::ui {

    // Text. Wraps to the width it gets, unless `white-space: nowrap`.
    class Label: public Element {

    public:
        explicit Label(std::string text = "");
        // Text made anew every frame: what `text` returns then.
        explicit Label(std::function<std::string()> text);

        void setSource(std::function<std::string()> text);

        Size measure(float maxWidth) override;
        void update(float dt) override;

    private:
        std::function<std::string()> source_;
    };

    class Button: public Element {

    public:
        explicit Button(std::string text = "", std::function<void()> onClick = {});

        void handle(InputEvent& event) override;
    };

    // On or off, as a ticked box. Type "checkbox".
    class Checkbox: public Element {

    public:
        explicit Checkbox(std::string text = "", bool value = false);

        [[nodiscard]] bool value() const { return value_; }
        void setValue(bool value);
        Checkbox& bind(bool& variable) { return bind(Binding(variable)); }
        Checkbox& bind(Binding<bool> value);
        Checkbox& onChange(std::function<void(bool)> handler);
        Element& setText(std::string text) override;
        void clear() override {}// its parts stay

        void handle(InputEvent& event) override;
        void update(float dt) override;

    protected:
        Checkbox(std::string type, std::string text, bool value);

    private:
        bool value_;
        Binding<bool> bound_;
        Label* label_{nullptr};
    };

    // The same, as a sliding switch. Type "switch".
    class Switch: public Checkbox {

    public:
        explicit Switch(std::string text = "", bool value = false);
    };

    // Bound to a variable that is beyond the range it shows the value as it is, with its thumb at that end.
    // What the user chooses is in the range.
    class Slider: public Element {

    public:
        // `step` 0 is continuous.
        Slider(float min, float max, float value, float step = 0.f);

        [[nodiscard]] float value() const { return value_; }
        void setValue(float value);
        [[nodiscard]] float min() const { return min_; }
        [[nodiscard]] float max() const { return max_; }
        [[nodiscard]] float step() const { return step_; }
        // The number next to it in a Panel follows.
        void setRange(float min, float max, float step = 0.f);
        Slider& bind(float& variable) { return bind(Binding(variable)); }
        Slider& bind(Binding<float> value);
        // Equal steps along it are equal factors of the value: for what spans several
        // orders of magnitude, as an exposure does. A range from 0 begins at a thousandth of it.
        Slider& setLogarithmic(bool logarithmic = true);
        [[nodiscard]] bool logarithmic() const { return logarithmic_; }
        // How the number beside it reads, as NumberField::setFormat: "%.1f m/s".
        Slider& setFormat(std::string printfFormat);
        Slider& setFormat(std::function<std::string(double)> format);
        Slider& onChange(std::function<void(float)> handler);
        // As if the user had: snaps to the step, writes the variable, tells the handlers.
        void choose(float value);
        void clear() override {}// its parts stay

        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        friend class Fields;// which puts a number next to it

        float min_, max_, step_, value_;
        bool logarithmic_{false};
        Binding<float> bound_;
        Element* fill_;
        Element* thumb_;
        std::function<std::string(double)> format_;
        std::function<void()> ranged_;// tells that number

        void show();
        // Where along it a value is, 0 to 1, and the other way round.
        [[nodiscard]] float shareOf(float value) const;
        [[nodiscard]] float valueAt(float share) const;
        void follow(float value);// shows it, in the range or not
        void put(float value, bool begins);
        // Goes to the place nearest to `value`, and tells. It begins an edit, unless it is
        // part of one that has.
        void take(float value, bool begins);
    };

    // One line of text to type in. Type "input".
    class TextField: public TextInput {

    public:
        explicit TextField(std::string text = "", std::string placeholder = "");

        TextField& bind(std::string& variable) { return bind(Binding(variable)); }
        TextField& bind(Binding<std::string> value);
        TextField& onChange(std::function<void(const std::string&)> handler);
        // Enter.
        TextField& onSubmit(std::function<void(const std::string&)> handler);

        Size measure(float maxWidth) override;
        void paint(Painter& painter, const Rect& content) override;
        void handle(InputEvent& event) override;
        void update(float dt) override;

    protected:
        void edited() override { typed_ = true; }
        [[nodiscard]] size_t indexAt(const Vector2& position) const override;

    private:
        std::function<void(const std::string&)> submit_;
        std::string before_;// what was there before the typing: Escape goes back to it
        bool typed_{false};
        float scrollX_{0.f};

        [[nodiscard]] float xOf(size_t index) const;
        // Where the text starts, from the left of the content.
        [[nodiscard]] float origin(float contentWidth) const;
    };

    // A number: dragged sideways to change it (with Shift ten times as fast, with Alt a
    // tenth), clicked to type it, or stepped with the arrow keys. One typed beyond its range
    // becomes the end of that, at Enter or when the field is left. A variable that is beyond it is
    // shown as it is.
    class NumberField: public TextField {

    public:
        // `decimals` below 0: as many as the step has.
        explicit NumberField(double value = 0.0, double step = 1.0, int decimals = -1);

        [[nodiscard]] double value() const { return value_; }
        void setValue(double value);
        void setRange(double min, double max);
        // What a drag of one UI unit adds; half the step unless given.
        void setDragSpeed(double perUnit) { speed_ = perUnit; }
        NumberField& bind(float& variable);
        NumberField& bind(double& variable);
        NumberField& bind(int& variable);
        NumberField& bind(Binding<double> value);
        NumberField& onChange(std::function<void(double)> handler);
        // How it reads while it is not typed in: as printf writes it, "%.1f m/s" or "%d %%",
        // or by a function of your own, which may give a word ("off" for 0). Typed in, it
        // is the number alone, and a number typed with its unit after it is read.
        NumberField& setFormat(std::string printfFormat);
        NumberField& setFormat(std::function<std::string(double)> format);

        Size measure(float maxWidth) override;
        void handle(InputEvent& event) override;
        void update(float dt) override;

    protected:
        void edited() override;

    private:
        friend class Fields;

        std::function<std::string(double)> format_;
        std::vector<std::string> fits_;// beside a slider: the texts it is wide enough for
        float fitsWidth_{-1.f}, fitsSize_{0.f};// their widest, at that font size

        double value_, step_;
        double min_{-std::numeric_limits<double>::infinity()}, max_{std::numeric_limits<double>::infinity()};
        int decimals_;
        Binding<double> number_;
        std::optional<double> speed_;
        bool fresh_{false}; // the press that comes now has brought the keyboard
        bool typing_{false};// the text is the user's, from when the keyboard comes until Enter
        bool armed_{false}, dragging_{false};
        float pressedAt_{0.f};
        double dragged_{0.0};
        std::optional<double> before_;// the first change since the keyboard came, for Escape
        std::optional<double> beyond_;// typed, and out of range

        void show();
        void follow(double value);// shows it, in the range or not
        void put(double value);
        void choose(double value);
    };

    // Three numbers. Type "vector".
    class VectorField: public Element {

    public:
        explicit VectorField(const Vector3& value = Vector3(), double step = 0.1);

        [[nodiscard]] const Vector3& value() const { return value_; }
        void setValue(const Vector3& value);
        VectorField& bind(Vector3& variable);
        VectorField& bind(Binding<Vector3> value);
        VectorField& onChange(std::function<void(const Vector3&)> handler);
        // 0, 1, 2: to give it a range, say.
        [[nodiscard]] NumberField& field(int axis) const { return *fields_[axis]; }
        void clear() override {}// its parts stay

        void update(float dt) override;

    private:
        Vector3 value_;
        Binding<Vector3> bound_;
        std::array<NumberField*, 3> fields_{};
    };

    // One of several, from a menu.
    class Select: public Element {

    public:
        explicit Select(std::vector<std::string> options, int index = 0);

        [[nodiscard]] int index() const { return index_; }
        void setIndex(int index);
        [[nodiscard]] const std::vector<std::string>& options() const { return options_; }
        void setOptions(std::vector<std::string> options);
        Select& bind(int& variable) { return bind(Binding(variable)); }
        Select& bind(Binding<int> value);
        Select& onChange(std::function<void(int)> handler);

        Size measure(float maxWidth) override;
        void paint(Painter& painter, const Rect& content) override;
        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        std::vector<std::string> options_;
        int index_;
        Binding<int> bound_;

        void open();
        void choose(int index);
    };

    // A colour, picked from a field of saturation and brightness and a strip of
    // hues. Type "color".
    class ColorField: public Element {

    public:
        explicit ColorField(const Color& color = Color(0xffffff));

        [[nodiscard]] Color value() const { return value_.toColor(); }
        void setValue(const Color& color);
        ColorField& bind(Color& variable) { return bind(Binding(variable)); }
        ColorField& bind(Binding<Color> value);
        ColorField& onChange(std::function<void(const Color&)> handler);

        Size measure(float maxWidth) override;
        void paint(Painter& painter, const Rect& content) override;
        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        class Picker;
        Rgba value_;
        Binding<Color> bound_;

        void choose(const Rgba& color);
    };

    // How far along: 0 to 1.
    class Progress: public Element {

    public:
        explicit Progress(float value = 0.f);

        [[nodiscard]] float value() const { return value_; }
        void setValue(float value);
        // Shown, never written.
        Progress& bind(std::function<float()> value);
        // Words on the bar, which is then tall enough for them: "+3.2 V", "42 %". Empty:
        // the thin bar again.
        Element& setText(std::string text) override;
        // Asked every frame, as the value is.
        Progress& bindText(std::function<std::string()> text);
        void clear() override {}// its parts stay
        void update(float dt) override;

    private:
        float value_{-1.f};
        std::function<float()> source_;
        std::function<std::string()> words_;
        Element* fill_;
        Element* label_;
    };

    // A picture: a texture, or an SVG. It has the picture's size unless the style
    // gives it another, and the picture's shape if that gives one side only. An SVG
    // keeps its shape in any box. Type "img"; "svg" for one that markup writes out.
    class ImageView: public Element {

    public:
        explicit ImageView(std::shared_ptr<Texture> texture = nullptr);
        explicit ImageView(std::shared_ptr<Svg> svg, std::string type = "img");

        void setTexture(std::shared_ptr<Texture> texture);
        void setSvg(std::shared_ptr<Svg> svg);

        Size measure(float maxWidth) override;
        float minContentWidth() override;
        void paint(Painter& painter, const Rect& content) override;

    private:
        std::shared_ptr<Texture> texture_;// of an SVG: at the size it was shown last
        std::shared_ptr<Svg> svg_;
    };

    // threepp's Plot as part of an interface: axes, ticks, a legend and any number
    // of series, laid out for whatever size the element gets, in the colours and
    // the font of its style. Samples go to its series, as they do there:
    //
    //   auto& plot = panel.plot({.title = "Tool speed", .yLabel = "mm/s", .window = 10});
    //   auto speed = plot.addSeries("speed");
    //   ...
    //   speed->add(time, value);
    class Plot: public Element {

    public:
        using Options = threepp::Plot::Options;
        using Series = threepp::Plot::Series;

        explicit Plot(const Options& options = {});
        // Shows a plot there is already, one in a PlotOverlay say, here as well.
        explicit Plot(std::shared_ptr<threepp::Plot> plot);

        std::shared_ptr<Series> addSeries(const std::string& name = {}, const std::optional<Color>& color = {});
        // For its limits and the rest.
        [[nodiscard]] const std::shared_ptr<threepp::Plot>& plot() const { return plot_; }

        Size measure(float maxWidth) override;
        void paint(Painter& painter, const Rect& content) override;
        void update(float dt) override;

    private:
        std::shared_ptr<threepp::Plot> plot_;
        size_t shown_{0};
    };

    // The last values of a signal as a bare line: its shape, where there is no
    // room for a Plot.
    class Sparkline: public Element {

    public:
        explicit Sparkline(size_t capacity = 120);

        void push(float value);
        void setValues(std::vector<float> values);
        // Without a range it fits itself to what it shows.
        void setRange(float min, float max);

        void paint(Painter& painter, const Rect& content) override;

    private:
        size_t capacity_, across_;// how many it keeps, and how many its width has room for
        std::vector<float> values_;
        bool fixed_{false};
        float min_{0.f}, max_{1.f};
    };

    // Whatever `draw` draws: gauges, maps, crosshairs. Call markForPaint() when
    // it would draw something else.
    class Drawing: public Element {

    public:
        explicit Drawing(std::function<void(Painter&, const Rect&)> draw);

        void paint(Painter& painter, const Rect& content) override;

    private:
        std::function<void(Painter&, const Rect&)> draw_;
    };

    class Section;

    // Adds whole rows, a name on the left and a control on the right:
    //
    //   panel.slider("Speed", vehicle.speed, 0, 10);
    //   panel.checkbox("Lights", lights).onChange([&](bool on) { ... });
    //
    // The forms that take a reference are bound to that variable, which has to
    // live as long as the row.
    class Fields: public Element {

    public:
        using Element::Element;

        Slider& slider(const std::string& name, float& variable, float min, float max, float step = 0.f);
        Slider& slider(const std::string& name, float value, float min, float max, std::function<void(float)> onChange, float step = 0.f);
        // Whole numbers.
        Slider& slider(const std::string& name, int& variable, int min, int max);
        // What `value` reads and writes: a member through its setter, say.
        Slider& slider(const std::string& name, Binding<float> value, float min, float max, float step = 0.f);
        NumberField& number(const std::string& name, float& variable, double step = 0.1);
        NumberField& number(const std::string& name, int& variable);
        // X, Y and Z next to each other.
        VectorField& vector(const std::string& name, Vector3& variable, double step = 0.1);
        VectorField& vector(const std::string& name, Binding<Vector3> value, double step = 0.1);
        Checkbox& checkbox(const std::string& name, bool& variable);
        Checkbox& checkbox(const std::string& name, bool value, std::function<void(bool)> onChange);
        Select& select(const std::string& name, int& variable, std::vector<std::string> options);
        Select& select(const std::string& name, int index, std::vector<std::string> options, std::function<void(int)> onChange);
        TextField& textField(const std::string& name, std::string& variable);
        ColorField& color(const std::string& name, Color& variable);
        Button& button(const std::string& name, std::function<void()> onClick);
        // A readout, asked for its text every frame.
        Label& value(const std::string& name, std::function<std::string()> text);
        Plot& plot(const Plot::Options& options = {});
        Sparkline& sparkline(const std::string& name, size_t capacity = 120);
        Label& label(const std::string& text);
        Element& separator();
        // A heading that folds away what is under it.
        Section& section(const std::string& title, bool open = true);

        // A row with a control of your own. Next to a Slider goes a field that shows
        // its number and takes one typed in.
        Element& row(const std::string& name, std::shared_ptr<Element> control);

        // Where the rows go.
        [[nodiscard]] virtual Element& body() { return *this; }
        // Takes the rows away; the title stays.
        void clear() override;

    private:
        static std::shared_ptr<Element> withNumber(const std::shared_ptr<Slider>& slider);
    };

    // A box with a title. On the root it floats at the top left until the style
    // says otherwise, and with a title it is then moved by it and folded, as a
    // window would be: setMovable(false) and setCollapsible(false) keep it still.
    class Panel: public Fields {

        friend class Dock;

    public:
        explicit Panel(std::string title = "");

        Element& setText(std::string title) override;
        // Dragged by its title.
        Panel& setMovable(bool movable = true);
        // Pulled larger and smaller by its left, right and lower edge.
        Panel& setResizable(bool resizable = true);
        // Folded by a double click on its title, and on the root also by the arrow in it.
        Panel& setCollapsible(bool collapsible = true);
        void setCollapsed(bool collapsed);
        [[nodiscard]] bool collapsed() const { return collapsed_; }
        // What it is now: as it was told, or as it floats.
        [[nodiscard]] bool movable() const;
        [[nodiscard]] bool collapsible() const;

        void update(float dt) override;
        void paint(Painter& painter, const Rect& content) override;

        [[nodiscard]] Element& body() override { return *body_; }
        [[nodiscard]] Element& title() { return *title_; }
        void handle(InputEvent& event) override;

    private:
        Element* title_;
        Element* body_;
        std::optional<bool> movable_, collapsible_;// unset: as it floats
        bool collapsed_{false}, moving_{false}, dragged_{false};
        Vector2 pressed_;
        Vector2 grab_;
        std::vector<std::shared_ptr<Element>> grips_;
        std::vector<Declaration> folded_;// the sizes it had, for when it unfolds

        [[nodiscard]] bool onTitle(const Vector2& point) const;
        // On the root with a title to hold it by.
        [[nodiscard]] bool floats() const;
        [[nodiscard]] bool hasArrow() const;
        // Put against the right or the lower edge, by `left: auto` or `top: auto`.
        [[nodiscard]] bool fromRight() const;
        [[nodiscard]] bool fromBottom() const;
    };

    class Section: public Fields {

    public:
        explicit Section(std::string title, bool open = true);

        void setOpen(bool open);
        [[nodiscard]] bool isOpen() const;
        [[nodiscard]] Element& body() override { return *body_; }

    private:
        Element* body_;
    };

    class Tabs: public Element {

    public:
        Tabs();

        // Adds a page and returns it to be filled.
        Fields& addPage(const std::string& name);
        // The same with a cross on its tab. `onClose` hears of the press and says
        // whether the page goes: not yet, if there is something to ask first.
        Fields& addPage(const std::string& name, std::function<bool()> onClose);
        void removePage(const Element& page);
        // Takes all pages away.
        void clear() override;
        void setPageName(const Element& page, const std::string& name);
        [[nodiscard]] int indexOf(const Element& page) const;
        [[nodiscard]] int count() const;
        void select(int index);
        [[nodiscard]] int selected() const { return selected_; }
        Tabs& onChange(std::function<void(int)> handler);

    private:
        class Tab;
        Element* bar_;
        Element* pages_;
        int selected_{-1};

        [[nodiscard]] Element* pageOf(const Element& tab) const;
    };

    // A number with that many decimals; below 0, as many as it needs, up to 6.
    [[nodiscard]] std::string format(double value, int decimals = -1);
    // As printf writes it with one %f, %d or %g in it ("%.1f m/s", "%+.2f V", "%d %%"), and
    // with a point whatever the locale.
    [[nodiscard]] std::string format(double value, std::string_view printfFormat);

}// namespace threepp::ui

#endif//THREEPP_UI_WIDGETS_HPP
