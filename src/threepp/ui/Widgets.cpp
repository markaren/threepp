
#include "threepp/ui/Widgets.hpp"

#include "threepp/textures/Texture.hpp"
#include "threepp/ui/Document.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr float kInfinity = std::numeric_limits<float>::infinity();

    std::string percent(float share) { return utils::writeNumber(std::clamp(share, 0.f, 1.f) * 100.f) + "%"; }

    std::string pixels(float v) { return utils::writeNumber(v) + "px"; }

    bool activates(const InputEvent& e) {
        return e.type == InputEvent::Type::KeyDown && (e.key == Key::ENTER || e.key == Key::SPACE);
    }

    int decimalsOf(double step) {
        int n = 0;
        // Up to 6, and for a smaller step as far as its first digit.
        for (double s = std::abs(step); n < (s < 1.0 ? 12 : 6) && std::abs(s - std::round(s)) > 1.0e-6 * std::min(s, 1.0); s *= 10.0) ++n;
        return n;
    }

    // Whether a step to `next` goes further from the range than `value` is already.
    bool furtherOut(double next, double value, double min, double max) {
        return (value > max && next >= value) || (value < min && next <= value);
    }

    // A chevron about `c`: down, or to the right.
    void chevron(Painter& painter, const Vector2& c, bool down, const Rgba& color) {
        constexpr float a = 3.5f, b = 2.f;
        if (down) painter.polyline({{c.x - a, c.y - b}, {c.x, c.y + b}, {c.x + a, c.y - b}}, 1.5f, color);
        else painter.polyline({{c.x - b, c.y - a}, {c.x + b, c.y}, {c.x - b, c.y + a}}, 1.5f, color);
    }

    // The box of a checkbox, with its tick.
    class Tick: public Element {
    public:
        Tick() { addClass("ui-box"); }
        void paint(Painter& painter, const Rect& box) override {
            if (!parent() || !parent()->is(Checked)) return;
            const auto at = [&](float x, float y) { return Vector2(box.x + box.w * x, box.y + box.h * y); };
            painter.polyline({at(0.16f, 0.52f), at(0.40f, 0.76f), at(0.84f, 0.24f)}, 1.8f, style().looks.color);
        }
    };

}// namespace

std::string threepp::ui::format(double value, int decimals) {
    std::string s = utils::writeNumber(value, decimals < 0 ? 6 : std::min(decimals, 12));
    if (decimals < 0 && s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    // "-0.0" is a rounded nothing.
    if (!s.empty() && s[0] == '-' && s.find_first_not_of("-0.") == std::string::npos) s.erase(0, 1);
    return s;
}

std::string threepp::ui::format(double value, std::string_view f) {

    std::string out;
    for (size_t i = 0; i < f.size(); ++i) {
        if (f[i] != '%') {
            out += f[i];
            continue;
        }
        if (i + 1 < f.size() && f[i + 1] == '%') {
            out += '%';
            ++i;
            continue;
        }
        // %[flags][width][.precision]conversion; the width is left out.
        size_t k = i + 1;
        bool plus = false;
        while (k < f.size() && std::string_view("-+ #0").find(f[k]) != std::string_view::npos) plus |= f[k++] == '+';
        while (k < f.size() && f[k] >= '0' && f[k] <= '9') ++k;
        int precision = -1;
        if (k < f.size() && f[k] == '.') {
            precision = 0;
            for (++k; k < f.size() && f[k] >= '0' && f[k] <= '9'; ++k) precision = std::min(precision * 10 + (f[k] - '0'), 12);
        }
        if (k >= f.size()) {
            out += f.substr(i);
            break;
        }
        std::string number;
        switch (f[k]) {
            case 'd':
            case 'i':
            case 'u': number = format(std::round(value), 0); break;
            case 'f':
            case 'F': number = format(value, precision < 0 ? 6 : precision); break;
            case 'g':
            case 'G':
            case 'e':
            case 'E': number = format(value, precision); break;
            default:// not a number's
                out += f.substr(i, k - i + 1);
                i = k;
                continue;
        }
        if (plus && !number.empty() && number[0] != '-') number.insert(number.begin(), '+');
        out += number;
        i = k;
    }
    return out;
}

// ---- Label ---------------------------------------------------------------------------

Label::Label(std::string text): Element("label") { text_ = std::move(text); }

Label::Label(std::function<std::string()> text): Element("label"), source_(std::move(text)) {}

void Label::setSource(std::function<std::string()> text) { source_ = std::move(text); }

Size Label::measure(float maxWidth) {
    Size s = Element::measure(maxWidth);
    // Without text it keeps its line, so what is under it stays where it is.
    if (text_.empty()) s.h = style().layout.lineHeight * style().layout.fontSize;
    return s;
}

void Label::update(float) {
    if (source_) setText(source_());
}

// ---- Button ----------------------------------------------------------------------------

Button::Button(std::string text, std::function<void()> click): Element("button") {
    text_ = std::move(text);
    setFocusable(true);
    if (click) onClick(std::move(click));
}

void Button::handle(InputEvent& event) {
    if (event.target != this || !activates(event)) return;
    event.handled = true;
    InputEvent click{InputEvent::Type::Click};
    click.position = bounds().center();
    send(click);
}

// ---- Checkbox ---------------------------------------------------------------------------

Checkbox::Checkbox(std::string text, bool value): Checkbox("checkbox", std::move(text), value) {
    insert(0, std::make_shared<Tick>());
}

Checkbox::Checkbox(std::string type, std::string text, bool value): Element(std::move(type)), value_(value) {
    setFocusable(true);
    setChecked(value);
    Checkbox::setText(std::move(text));
}

Element& Checkbox::setText(std::string text) {
    if (text.empty() && !label_) return *this;
    if (!label_) label_ = &add<Label>();
    label_->setText(text);
    text_ = std::move(text);
    return *this;
}

void Checkbox::setValue(bool value) {
    value_ = value;
    setChecked(value);
}

Checkbox& Checkbox::bind(Binding<bool> value) {
    bound_ = std::move(value);
    setValue(bound_.read());
    return *this;
}

Checkbox& Checkbox::onChange(std::function<void(bool)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(value_); });
    return *this;
}

void Checkbox::handle(InputEvent& event) {
    const bool key = event.target == this && activates(event);
    if (event.type != InputEvent::Type::Click && !key) return;
    event.handled = true;
    beginEdit();
    setValue(!value_);
    if (bound_.write) bound_.write(value_);
    changed();
    endEdit();
}

void Checkbox::update(float) {
    if (!bound_.read) return;
    if (const bool now = bound_.read(); now != value_) setValue(now);
}

Switch::Switch(std::string text, bool value): Checkbox("switch", std::move(text), value) {
    auto track = std::make_shared<Element>();
    track->addClass("ui-track");
    track->add<Element>().addClass("ui-knob");
    insert(0, std::move(track));
}

// ---- Slider -------------------------------------------------------------------------------

Slider::Slider(float min, float max, float value, float step)
    : Element("slider"), min_(min), max_(max), step_(step), value_(std::clamp(value, std::min(min, max), std::max(min, max))) {
    setFocusable(true);
    auto& track = add<Element>();
    track.addClass("ui-track");
    fill_ = &track.add<Element>().addClass("ui-fill");
    thumb_ = &add<Element>().addClass("ui-thumb");
    show();
}

namespace {

    // Of a logarithmic slider from 0, the value its left end stands for.
    float leastOf(float min, float max) { return min > 0.f ? min : std::abs(max - min) * 1.0e-3f; }

}// namespace

Slider& Slider::setLogarithmic(bool logarithmic) {
    logarithmic_ = logarithmic;
    show();
    return *this;
}

Slider& Slider::setFormat(std::string printfFormat) {
    return setFormat([f = std::move(printfFormat)](double v) { return format(v, f); });
}

Slider& Slider::setFormat(std::function<std::string(double)> format) {
    format_ = std::move(format);
    if (ranged_) ranged_();
    return *this;
}

float Slider::shareOf(float value) const {
    if (max_ == min_) return 0.f;
    if (!logarithmic_ || min_ < 0.f || max_ <= min_) return (value - min_) / (max_ - min_);
    const float least = leastOf(min_, max_);
    if (value <= least) return 0.f;
    return std::log(value / least) / std::log(max_ / least);
}

float Slider::valueAt(float share) const {
    if (!logarithmic_ || min_ < 0.f || max_ <= min_) return min_ + share * (max_ - min_);
    const float least = leastOf(min_, max_);
    // From 0 the first stretch is 0 itself.
    if (min_ <= 0.f && share <= 1.0e-3f) return min_;
    return least * std::pow(max_ / least, share);
}

void Slider::show() {
    const float share = std::clamp(shareOf(value_), 0.f, 1.f);
    fill_->setStyle("width", percent(share));
    // Its left edge goes from the left end to the right end less its own width.
    thumb_->setStyle("left", percent(share));
    thumb_->setStyle("translate", "-" + percent(share) + " 0");
}

void Slider::setValue(float value) {
    follow(std::clamp(value, std::min(min_, max_), std::max(min_, max_)));
}

void Slider::follow(float value) {
    if (value == value_) return;
    value_ = value;
    show();
}

void Slider::setRange(float min, float max, float step) {
    min_ = min;
    max_ = max;
    step_ = step;
    if (!bound_.read) value_ = std::clamp(value_, std::min(min, max), std::max(min, max));
    show();
    if (ranged_) ranged_();
}

Slider& Slider::bind(Binding<float> value) {
    bound_ = std::move(value);
    follow(bound_.read());
    return *this;
}

Slider& Slider::onChange(std::function<void(float)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(value_); });
    return *this;
}

void Slider::take(float value, bool begins) {
    const float least = std::min(min_, max_), most = std::max(min_, max_);
    value = std::clamp(value, least, most);
    if (step_ > 0.f) {
        // By whole steps from min_, as many as the range has. A step such as 0.1 is a little off.
        const double steps = std::floor((static_cast<double>(most) - least) / step_ * (1.0 + 1.0e-6) + 1.0e-3);
        const double n = std::min(std::round(std::abs(static_cast<double>(value) - min_) / step_), steps);
        value = std::clamp(static_cast<float>(min_ + (max_ < min_ ? -n : n) * step_), least, most);
    }
    put(value, begins);
}

void Slider::put(float value, bool begins) {
    if (value == value_) return;
    if (begins) beginEdit();
    follow(value);
    if (bound_.write) bound_.write(value_);
    changed();
}

void Slider::choose(float value) {
    take(value, true);
    if (!is(Active)) endEdit();// otherwise it ends with the press
}

void Slider::handle(InputEvent& event) {
    switch (event.type) {
        case InputEvent::Type::PointerDown:
        case InputEvent::Type::PointerMove: {
            if (event.type == InputEvent::Type::PointerMove ? !is(Active) : event.button != 0) return;
            const Rect box = bounds();
            const float half = thumb_->bounds().w * 0.5f;
            if (box.w > 2.f * half) take(valueAt(std::clamp((event.position.x - box.x - half) / (box.w - 2.f * half), 0.f, 1.f)), true);
            break;
        }
        case InputEvent::Type::KeyDown: {
            // To the right is towards `max`, also where that is the smaller.
            const float step = (step_ > 0.f ? std::copysign(step_, max_ - min_) : (max_ - min_) / 100.f) * (event.mods & InputEvent::Shift ? 10.f : 1.f);
            const auto by = [this, shift = (event.mods & InputEvent::Shift) != 0](float d) {
                // Logarithmic: a hundredth of the way along it, whatever that is in value.
                const float to = logarithmic_ ? valueAt(std::clamp(shareOf(value_) + std::copysign(shift ? 0.1f : 0.01f, d), 0.f, 1.f)) : value_ + d;
                if (logarithmic_ && step_ > 0.f && std::abs(to - value_) < step_) d = std::copysign(step_, d);
                else d = to - value_;
                if (!furtherOut(value_ + d, value_, std::min(min_, max_), std::max(min_, max_))) take(value_ + d, true);
            };
            if (event.key == Key::RIGHT || event.key == Key::UP) by(step);
            else if (event.key == Key::LEFT || event.key == Key::DOWN) by(-step);
            else if (event.key == Key::HOME) take(min_, true);
            else if (event.key == Key::END) take(max_, true);
            else return;
            event.handled = true;
            break;
        }
        case InputEvent::Type::PointerUp:
        case InputEvent::Type::KeyUp:
        case InputEvent::Type::Blur: endEdit(); break;
        default: break;
    }
}

void Slider::update(float) {
    if (bound_.read) follow(bound_.read());
}

// ---- TextField ------------------------------------------------------------------------------

TextField::TextField(std::string text, std::string placeholder): TextInput("input", std::move(text), std::move(placeholder)) {}

TextField& TextField::bind(Binding<std::string> value) {
    bound_ = std::move(value);
    setText(bound_.read());
    return *this;
}

TextField& TextField::onChange(std::function<void(const std::string&)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(text_); });
    return *this;
}

TextField& TextField::onSubmit(std::function<void(const std::string&)> handler) {
    submit_ = std::move(handler);
    return *this;
}

Size TextField::measure(float maxWidth) {
    // The width is the style's or the row's, not the text's: a field that grows
    // as you type is hard to aim at.
    const auto& l = style().layout;
    return {std::min(maxWidth, 12.f * l.fontSize), l.lineHeight * l.fontSize};
}

float TextField::xOf(size_t index) const {
    const auto& l = style().layout;
    return font().width(std::string_view(text_).substr(0, index), l.fontSize, l.letterSpacing);
}

float TextField::origin(float contentWidth) const {
    const float spare = contentWidth - xOf(text_.size()) - 1.f;// the caret's
    const TextAlign align = style().layout.textAlign;
    if (spare <= 0.f || align == TextAlign::Left) return -scrollX_;
    return align == TextAlign::Right ? spare : spare * 0.5f;
}

size_t TextField::indexAt(const Vector2& position) const {
    const auto& l = style().layout;
    const Rect box = contentBox();
    const float x = position.x - box.x - origin(box.w);
    float at = 0.f;
    for (size_t i = 0; i < text_.size();) {
        size_t after = i;
        const float w = font().advance(nextCodePoint(text_, after), l.fontSize) + l.letterSpacing;
        if (x < at + w * 0.5f) return i;
        at += w;
        i = after;
    }
    return text_.size();
}

void TextField::handle(InputEvent& event) {

    if (event.type == InputEvent::Type::Focus) {
        typed_ = false;
        before_ = text_;
    }
    if (event.type == InputEvent::Type::KeyDown) {
        if (event.key == Key::ENTER) {
            endEdit();
            typed_ = false;
            before_ = text_;
            if (!submit_) return;
            event.handled = true;
            submit_(text_);
            return;
        }
        if (event.key == Key::ESCAPE) {
            // What was there before the typing. Escape goes on from here, to take the
            // keyboard away or to close a dialog.
            if (typed_ && text_ != before_) replace(0, text_.size(), before_);
            typed_ = false;
            endEdit();
            return;
        }
    }
    TextInput::handle(event);
}

void TextField::update(float dt) {
    TextInput::update(dt);
    if (is(Focused) && !typed_) before_ = text_;// the program may have set another
}

void TextField::paint(Painter& painter, const Rect& content) {

    const auto& l = style().layout;
    const auto& face = font();
    const Rgba& color = style().looks.color;
    const float line = l.lineHeight * l.fontSize;
    const float top = content.y + (content.h - line) * 0.5f;
    const float ascent = face.ascent(l.fontSize), descent = face.descent(l.fontSize);
    const float baseline = top + (line - ascent - descent) * 0.5f + ascent;

    const float caretX = xOf(caret_);
    if (is(Focused)) scrollX_ = std::clamp(scrollX_, caretX - content.w + 1.f, caretX);
    scrollX_ = std::clamp(scrollX_, 0.f, std::max(0.f, xOf(text_.size()) - content.w + 1.f));
    const float x = content.x + origin(content.w);

    painter.pushClip({content.x, content.y - 2.f, content.w, content.h + 4.f});
    if (caret_ != mark_) {
        const float a = xOf(std::min(caret_, mark_)), b = xOf(std::max(caret_, mark_));
        painter.fill({x + a, top, b - a, line}, style().looks.borderColor.withAlpha(0.45f));
    }
    if (text_.empty() && !placeholder_.empty()) painter.text(placeholder_, x, baseline, face, l.fontSize, color.faded(0.45f));
    painter.text(text_, x, baseline, face, l.fontSize, color, l.letterSpacing);
    if (caretShown()) painter.fill({std::floor(x + caretX), top + 1.f, 1.f, line - 2.f}, color);
    painter.popClip();
}

// ---- NumberField --------------------------------------------------------------------------

NumberField::NumberField(double value, double step, int decimals)
    : value_(value), step_(step), decimals_(decimals < 0 ? decimalsOf(step) : decimals) {
    addClass("ui-number");
    show();
}

void NumberField::show() {
    setText(format_ ? format_(value_) : format(value_, decimals_));
    typing_ = false;
    beyond_.reset();
    setClass("ui-invalid", false);
}

void NumberField::setValue(double value) {
    follow(std::clamp(value, min_, max_));
}

void NumberField::follow(double value) {
    if (value == value_) return;
    value_ = value;
    show();
}

void NumberField::setRange(double min, double max) {
    min_ = std::min(min, max);
    max_ = std::max(min, max);
    if (!number_.read) setValue(value_);
}

void NumberField::choose(double value) {
    put(std::clamp(value, min_, max_));
}

void NumberField::put(double value) {
    if (value == value_ || readOnly_) return;
    beginEdit();
    if (!before_) before_ = value_;
    value_ = value;
    if (number_.write) number_.write(value_);
}

NumberField& NumberField::bind(Binding<double> value) {
    number_ = std::move(value);
    follow(number_.read());
    return *this;
}

NumberField& NumberField::bind(float& variable) {
    return bind({[&variable] { return static_cast<double>(variable); }, [&variable](double v) { variable = static_cast<float>(v); }});
}

NumberField& NumberField::bind(double& variable) {
    return bind(Binding(variable));
}

NumberField& NumberField::bind(int& variable) {
    return bind({[&variable] { return static_cast<double>(variable); }, [&variable](double v) {
                     using Limits = std::numeric_limits<int>;
                     variable = static_cast<int>(std::lround(std::clamp<double>(v, Limits::min(), Limits::max())));
                 }});
}

NumberField& NumberField::onChange(std::function<void(double)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(value_); });
    return *this;
}

Size NumberField::measure(float maxWidth) {
    if (fits_.empty()) return TextField::measure(maxWidth);
    const auto& l = style().layout;
    // Laid out again whenever its number changes; what it is wide enough for changes only with the range.
    if (fitsWidth_ < 0.f || fitsSize_ != l.fontSize) {
        fitsWidth_ = 0.f;
        for (const auto& text : fits_) fitsWidth_ = std::max(fitsWidth_, font().width(text, l.fontSize, l.letterSpacing));
        fitsSize_ = l.fontSize;
    }
    return {std::min(maxWidth, std::ceil(fitsWidth_) + 2.f), l.lineHeight * l.fontSize};// and the caret
}

NumberField& NumberField::setFormat(std::string printfFormat) {
    return setFormat([f = std::move(printfFormat)](double v) { return format(v, f); });
}

NumberField& NumberField::setFormat(std::function<std::string(double)> format) {
    format_ = std::move(format);
    if (!typing_) show();
    return *this;
}

void NumberField::edited() {
    const std::string typed = utils::trim(text_);
    std::string_view rest = typed;
    double v = 0.0;
    // With a format, "2.5 m/s" is 2.5.
    const bool number = utils::readNumber(rest, v) && (rest.empty() || format_);
    const bool inside = number && v >= min_ && v <= max_;
    // What it was already is no mistake, wherever that is.
    const bool same = number && format(v, decimals_) == format(value_, decimals_);
    typing_ = true;
    beyond_.reset();
    if (number && !inside && !same) beyond_ = v;
    setClass("ui-invalid", !inside && !same);
    if (inside) choose(v);
}

void NumberField::handle(InputEvent& event) {

    const auto finer = [&event] { return event.mods & InputEvent::Shift ? 10.0 : event.mods & InputEvent::Alt ? 0.1
                                                                                                              : 1.0; };
    const auto to = [this](double value, bool back = false) {
        const double was = value_;
        if (back) put(value);
        else choose(value);
        show();
        if (value_ != was) changed();
    };

    switch (event.type) {
        case InputEvent::Type::Focus:
            fresh_ = typing_ = true;
            before_.reset();
            if (format_) setText(format(value_, decimals_));// the number alone, to type in
            break;
        case InputEvent::Type::PointerDown:
            // A press on a number that is not being typed in may become a drag.
            armed_ = event.button == 0 && fresh_;
            pressedAt_ = event.position.x;
            dragging_ = false;
            if (armed_) {
                selectAll();// to type in its place, if it is not
                return;
            }
            typing_ = true;
            break;
        case InputEvent::Type::DoubleClick: selectAll(); return;
        case InputEvent::Type::PointerMove:
            if (!armed_ || !is(Active)) break;
            if (!dragging_) {
                if (std::abs(event.position.x - pressedAt_) < 4.f) return;
                dragging_ = true;
                dragged_ = value_;
                blur();
                return;
            }
            {
                // On from where the pointer would have it, and not from the rounded
                // value: many small steps add up to one large.
                const double on = dragged_ + event.delta.x * speed_.value_or(step_ * 0.5) * finer();
                if (furtherOut(on, value_, min_, max_)) return;
                dragged_ = std::clamp(on, min_, max_);
                const double scale = std::pow(10.0, decimals_);
                to(std::round(dragged_ * scale) / scale);
            }
            return;
        case InputEvent::Type::PointerUp:
            if (dragging_) endEdit();
            armed_ = dragging_ = false;
            break;
        case InputEvent::Type::KeyDown:
            if (event.key == Key::UP || event.key == Key::DOWN) {
                if (number_.read) follow(number_.read());// from what it is now
                const double next = value_ + (event.key == Key::UP ? step_ : -step_) * finer();
                if (!furtherOut(next, value_, min_, max_)) to(next);
                event.handled = true;
                return;
            }
            if (event.key == Key::ESCAPE) {
                to(before_.value_or(value_), true);
                endEdit();
                return;
            }
            if (event.key != Key::ENTER) {
                typing_ = true;
                break;
            }
            // Enter is the end of it: the number is taken, and the keys are the scene's again,
            // which a field that kept the focus would go on taking from it.
            TextField::handle(event);
            blur();
            return;
        case InputEvent::Type::Blur:
            if (beyond_) to(*beyond_);
            else show();// as it was understood
            before_.reset();
            break;
        case InputEvent::Type::KeyUp:
            if (event.key == Key::UP || event.key == Key::DOWN) endEdit();
            break;
        default: break;
    }
    TextField::handle(event);
}

void NumberField::update(float dt) {
    fresh_ = false;
    setClass("ui-dragging", dragging_);
    if (typing_ && !is(Focused)) show();// disabled meanwhile, it has heard no Blur
    // Not while it is being typed in: 1.50 would turn into 1.5 under the caret.
    if (number_.read && !typing_) follow(number_.read());
    TextField::update(dt);
}

// ---- VectorField ----------------------------------------------------------------------------

VectorField::VectorField(const Vector3& value, double step): Element("vector"), value_(value) {

    for (int i = 0; i < 3; ++i) {
        const auto axis = [this, i]() -> float& { return i == 0 ? value_.x : i == 1 ? value_.y
                                                                                    : value_.z; };
        add<Label>(i == 0 ? "X" : i == 1 ? "Y"
                                         : "Z")
                .addClass(i == 0 ? "ui-axis ui-x" : i == 1 ? "ui-axis ui-y"
                                                           : "ui-axis ui-z");
        fields_[i] = &add<NumberField>(axis(), step);
        fields_[i]->bind({[axis] { return static_cast<double>(axis()); }, [this, axis](double v) {
                              axis() = static_cast<float>(v);
                              if (bound_.write) bound_.write(value_);
                          }});
    }
}

void VectorField::setValue(const Vector3& value) { value_ = value; }

VectorField& VectorField::bind(Vector3& variable) { return bind(Binding(variable)); }

VectorField& VectorField::bind(Binding<Vector3> value) {
    bound_ = std::move(value);
    setValue(bound_.read());
    return *this;
}

VectorField& VectorField::onChange(std::function<void(const Vector3&)> handler) {
    // That of a number in it comes up here.
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(value_); });
    return *this;
}

void VectorField::update(float) {
    if (bound_.read) value_ = bound_.read();
}

// ---- Select ---------------------------------------------------------------------------------

Select::Select(std::vector<std::string> options, int index): Element("select"), options_(std::move(options)), index_(-1) {
    setFocusable(true);
    setIndex(index);
}

void Select::setIndex(int index) {
    if (index < 0 || index >= static_cast<int>(options_.size())) index = -1;
    if (index == index_) return;
    index_ = index;
    setText(index < 0 ? "" : options_[index]);
}

void Select::setOptions(std::vector<std::string> options) {
    options_ = std::move(options);
    const int index = index_;
    index_ = -2;
    setIndex(index);
    markForLayout();
}

Select& Select::bind(Binding<int> value) {
    bound_ = std::move(value);
    setIndex(bound_.read());
    return *this;
}

Select& Select::onChange(std::function<void(int)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(index_); });
    return *this;
}

Size Select::measure(float maxWidth) {
    const auto& l = style().layout;
    float w = 0.f;// of the widest, so that choosing does not move what is next to it
    for (const auto& o : options_) w = std::max(w, font().width(o, l.fontSize, l.letterSpacing));
    return {std::min(w, maxWidth), l.lineHeight * l.fontSize};
}

void Select::paint(Painter& painter, const Rect& content) {
    paintText(painter, content, style().looks.color);
    chevron(painter, {content.right() + 13.f, content.y + content.h * 0.5f}, true, style().looks.color.faded(0.7f));
}

void Select::choose(int index) {
    index = std::clamp(index, 0, static_cast<int>(options_.size()) - 1);
    if (index == index_ || options_.empty()) return;
    beginEdit();
    setIndex(index);
    if (bound_.write) bound_.write(index_);
    changed();
    endEdit();
}

namespace {

    // A line of the list that a Select opens.
    class Option: public Element {
    public:
        explicit Option(const std::string& text): Element("option") { text_ = text; }
        void mark(bool chosen) {
            setChecked(chosen);
            show_ = chosen;
        }
        void update(float) override {
            if (!show_ || bounds().h <= 0.f) return;// not before it has been laid out
            show_ = false;
            scrollIntoView();
        }

    private:
        bool show_{false};
    };

}// namespace

void Select::open() {

    Document* ui = document();
    if (!ui || options_.empty()) return;
    auto menu = std::make_shared<Element>("menu");
    for (int i = 0; i < static_cast<int>(options_.size()); ++i) {
        auto& option = menu->add<Option>(options_[i]);
        option.mark(i == index_);
        option.onClick([this, self = weak_from_this(), i] {
            const auto alive = self.lock();
            if (!alive) return;
            if (document()) document()->closePopupsOf(*this);
            choose(i);
        });
    }
    ui->openPopup(std::move(menu), *this);
}

void Select::handle(InputEvent& event) {
    if (event.target != this) return;
    if (event.type == InputEvent::Type::Click || activates(event)) {
        event.handled = true;
        if (document() && document()->popupOf(*this)) document()->closePopupsOf(*this);
        else open();
    } else if (event.type == InputEvent::Type::KeyDown && (event.key == Key::DOWN || event.key == Key::UP)) {
        event.handled = true;
        choose(index_ + (event.key == Key::DOWN ? 1 : -1));
        const Element* list = document() ? document()->popupOf(*this) : nullptr;
        for (int i = 0; list && i < static_cast<int>(list->children().size()); ++i) static_cast<Option&>(*list->children()[i]).mark(i == index_);
    }
}

void Select::update(float) {
    if (bound_.read) setIndex(bound_.read());
}

// ---- ColorField ---------------------------------------------------------------------------------

namespace {

    struct Hsv {
        float h{}, s{}, v{};// h in turns
    };

    Hsv toHsv(const Rgba& c) {
        const float hi = std::max({c.r, c.g, c.b}), lo = std::min({c.r, c.g, c.b}), d = hi - lo;
        Hsv out{0.f, hi > 0.f ? d / hi : 0.f, hi};
        if (d > 0.f) {
            if (hi == c.r) out.h = std::fmod((c.g - c.b) / d + 6.f, 6.f) / 6.f;
            else if (hi == c.g) out.h = ((c.b - c.r) / d + 2.f) / 6.f;
            else out.h = ((c.r - c.g) / d + 4.f) / 6.f;
        }
        return out;
    }

    Rgba toRgb(const Hsv& c) {
        const auto f = [&](float n) {
            const float k = std::fmod(n + c.h * 6.f, 6.f);
            return c.v - c.v * c.s * std::max(0.f, std::min({k, 4.f - k, 1.f}));
        };
        return {f(5.f), f(3.f), f(1.f), 1.f};
    }

}// namespace

class ColorField::Picker: public Element {

public:
    Picker(const Rgba& color, std::function<void(const Rgba&)> pick)
        : Element("picker"), color_(toHsv(color)), pick_(std::move(pick)) {}

    Size measure(float) override { return {kField, kField * 0.75f + kGap + kStrip}; }

    void paint(Painter& painter, const Rect& content) override {
        const Rect field = fieldOf(content), strip = stripOf(content);
        const Radii round{4.f, 4.f, 4.f, 4.f};
        BoxPaint p;
        p.radii = round;
        p.fill = {1.f, 1.f, 1.f, 1.f};
        p.fill2 = toRgb({color_.h, 1.f, 1.f});
        p.angle = std::numbers::pi_v<float> * 0.5f;
        painter.box(field, p);
        p.fill = {0.f, 0.f, 0.f, 0.f};
        p.fill2 = Rgba{0.f, 0.f, 0.f, 1.f};
        p.angle = std::numbers::pi_v<float>;
        painter.box(field, p);
        for (int i = 0; i < 6; ++i) {
            BoxPaint s;
            s.fill = toRgb({static_cast<float>(i) / 6.f, 1.f, 1.f});
            s.fill2 = toRgb({static_cast<float>(i + 1) / 6.f, 1.f, 1.f});
            s.angle = std::numbers::pi_v<float> * 0.5f;
            s.radii = {i == 0 ? 4.f : 0.f, i == 5 ? 4.f : 0.f, i == 5 ? 4.f : 0.f, i == 0 ? 4.f : 0.f};
            painter.box({strip.x + strip.w * static_cast<float>(i) / 6.f, strip.y, strip.w / 6.f, strip.h}, s);
        }
        const auto ring = [&](float x, float y) {
            painter.arc({x, y}, 7.f, 1.f, 0.f, 6.3f, {0.f, 0.f, 0.f, 0.6f});
            painter.arc({x, y}, 6.f, 2.f, 0.f, 6.3f, {1.f, 1.f, 1.f, 1.f});
        };
        ring(field.x + color_.s * field.w, field.y + (1.f - color_.v) * field.h);
        ring(strip.x + color_.h * strip.w, strip.y + strip.h * 0.5f);
    }

    void handle(InputEvent& event) override {
        const bool down = event.type == InputEvent::Type::PointerDown;
        if (!down && !(event.type == InputEvent::Type::PointerMove && is(Active))) return;
        const Rect field = fieldOf(contentBox()), strip = stripOf(contentBox());
        if (down) onStrip_ = event.position.y >= strip.y - kGap * 0.5f;
        if (onStrip_) color_.h = std::clamp((event.position.x - strip.x) / strip.w, 0.f, 0.9999f);
        else {
            color_.s = std::clamp((event.position.x - field.x) / field.w, 0.f, 1.f);
            color_.v = 1.f - std::clamp((event.position.y - field.y) / field.h, 0.f, 1.f);
        }
        markForPaint();
        pick_(toRgb(color_));
    }

private:
    static constexpr float kField = 200.f, kGap = 10.f, kStrip = 14.f;
    Hsv color_;
    std::function<void(const Rgba&)> pick_;
    bool onStrip_{false};

    static Rect fieldOf(const Rect& c) { return {c.x, c.y, c.w, c.h - kGap - kStrip}; }
    static Rect stripOf(const Rect& c) { return {c.x, c.bottom() - kStrip, c.w, kStrip}; }
};

ColorField::ColorField(const Color& color): Element("color"), value_(Rgba::fromColor(color)) { setFocusable(true); }

void ColorField::setValue(const Color& color) {
    const Rgba next = Rgba::fromColor(color);
    if (next == value_) return;
    value_ = next;
    markForPaint();
}

ColorField& ColorField::bind(Binding<Color> value) {
    bound_ = std::move(value);
    setValue(bound_.read());
    return *this;
}

ColorField& ColorField::onChange(std::function<void(const Color&)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent&) { handler(value()); });
    return *this;
}

void ColorField::choose(const Rgba& color) {
    if (color == value_) return;
    beginEdit();
    value_ = color;
    if (bound_.write) bound_.write(value());
    markForPaint();
    changed();
}

Size ColorField::measure(float maxWidth) {
    return {std::min(maxWidth, 90.f), style().layout.lineHeight * style().layout.fontSize};
}

void ColorField::paint(Painter& painter, const Rect& c) {
    const float side = std::min(c.h, 16.f);
    BoxPaint swatch;
    swatch.fill = value_;
    swatch.radii = {3.f, 3.f, 3.f, 3.f};
    swatch.border = style().looks.borderColor;
    swatch.borderWidth = 1.f;
    painter.box({c.x, c.y + (c.h - side) * 0.5f, side, side}, swatch);
    char hex[8];
    const std::uint32_t v = value_.packed();
    std::snprintf(hex, sizeof(hex), "#%02x%02x%02x", v & 255u, v >> 8 & 255u, v >> 16 & 255u);
    const auto& l = style().layout;
    const float ascent = font().ascent(l.fontSize), descent = font().descent(l.fontSize);
    painter.text(hex, c.x + side + 8.f, c.y + (c.h - ascent - descent) * 0.5f + ascent, font(), l.fontSize, style().looks.color);
}

void ColorField::handle(InputEvent& event) {
    if (event.target != this || (event.type != InputEvent::Type::Click && !activates(event)) || !document()) return;
    event.handled = true;
    if (document()->popupOf(*this)) {
        document()->closePopupsOf(*this);
        return;
    }
    auto menu = std::make_shared<Element>("menu");
    menu->setStyle("padding: 10px");
    auto& picker = menu->add<Picker>(value_, [this, self = weak_from_this()](const Rgba& c) {
        if (const auto alive = self.lock()) choose(c);
    });
    picker.on(InputEvent::Type::PointerUp, [this, self = weak_from_this()](InputEvent&) {
        if (const auto alive = self.lock()) endEdit();
    });
    document()->openPopup(std::move(menu), *this);
}

void ColorField::update(float) {
    if (bound_.read) setValue(bound_.read());
    // Escape closes the picker, and the button is let go of elsewhere.
    if (document() && !document()->popupOf(*this)) endEdit();
}

// ---- Progress, ImageView, plots, Drawing ------------------------------------------------------------

Progress::Progress(float value): Element("progress") {
    fill_ = &add<Element>().addClass("ui-fill");
    label_ = &add<Label>("").addClass("ui-text");
    label_->setVisible(false);
    setValue(value);
}

Element& Progress::setText(std::string text) {
    setClass("ui-labelled", !text.empty());
    label_->setVisible(!text.empty());
    label_->setText(text);
    text_ = std::move(text);
    return *this;
}

Progress& Progress::bindText(std::function<std::string()> text) {
    words_ = std::move(text);
    setText(words_());
    return *this;
}

void Progress::setValue(float value) {
    value = std::clamp(value, 0.f, 1.f);
    if (value == value_) return;
    value_ = value;
    fill_->setStyle("width", percent(value));
}

Progress& Progress::bind(std::function<float()> value) {
    source_ = std::move(value);
    setValue(source_());
    return *this;
}

void Progress::update(float) {
    if (source_) setValue(source_());
    if (words_) {
        if (auto now = words_(); now != text_) setText(std::move(now));
    }
}

ImageView::ImageView(std::shared_ptr<Texture> texture): Element("img"), texture_(std::move(texture)) {}

ImageView::ImageView(std::shared_ptr<Svg> svg, std::string type): Element(std::move(type)), svg_(std::move(svg)) {}

void ImageView::setTexture(std::shared_ptr<Texture> texture) {
    svg_ = nullptr;
    texture_ = std::move(texture);
    markForLayout();
}

void ImageView::setSvg(std::shared_ptr<Svg> svg) {
    if (svg && svg == svg_) return;
    texture_ = nullptr;
    svg_ = std::move(svg);
    markForLayout();
}

Size ImageView::measure(float maxWidth) {

    Size own;
    if (svg_) own = {svg_->width(), svg_->height()};
    else if (texture_ && !texture_->images().empty()) own = {static_cast<float>(texture_->image().width()), static_cast<float>(texture_->image().height())};
    if (own.w <= 0.f || own.h <= 0.f) return {};

    const auto& l = style().layout;
    const auto px = [](const Length& v) { return v.unit == Length::Px ? v.value : 0.f; };
    float w = own.w;
    if (!l.width.isAuto() && std::isfinite(maxWidth)) w = maxWidth;
    else if (l.height.unit == Length::Px) w = std::max(0.f, l.height.value - px(l.padding[0]) - px(l.padding[2]) - l.border[0] - l.border[2]) * own.w / own.h;
    w = std::min(w, maxWidth);
    return {w, w * own.h / own.w};
}

float ImageView::minContentWidth() {
    const auto& width = style().layout.width;
    return width.unit == Length::Px ? width.value : 0.f;
}

void ImageView::paint(Painter& painter, const Rect& content) {

    if (!svg_) {
        painter.image(content, texture_, style().radii);
        return;
    }
    // Whole pixels, as many as the texture has.
    const float s = painter.scale();
    const float x = std::round(content.x * s), y = std::round(content.y * s);
    const float w = std::round(content.right() * s) - x, h = std::round(content.bottom() * s) - y;
    if (w < 1.f || h < 1.f) return;
    const Rgba& text = style().looks.color;
    // What is all in the text's colour is made white and tinted, which costs
    // nothing when the colour changes.
    const bool tinted = svg_->inTextColor();
    texture_ = svg_->texture(static_cast<int>(w), static_cast<int>(h), tinted ? Rgba{1.f, 1.f, 1.f, 1.f} : text);
    painter.image({x / s, y / s, w / s, h / s}, texture_, style().radii, tinted ? text : Rgba{1.f, 1.f, 1.f, 1.f});
}

namespace {

    // What a threepp::Plot draws on in an interface. Its box is `box`; its y points
    // up where the interface's points down.
    class PlotSurface: public threepp::Plot::Surface {

    public:
        struct Ink {
            Rgba text, muted, grid, axis;
        };

        PlotSurface(Painter& painter, const Rect& box, const threepp::Plot& plot, const FontFace& face, float size, const Ink& ink)
            : painter_(painter), box_(box), plot_(plot), face_(face), size_(size), ink_(ink) {}

        Label label(const std::string& text, bool muted) override {
            labels_.emplace_back(text, muted);
            return {labels_.size() - 1, face_.width(text, size_), face_.ascent(size_) + face_.descent(size_)};
        }

        void place(const Label& label, float x, float y, bool turned) override {
            const auto& [text, muted] = labels_[label.id];
            const Rgba& color = muted ? ink_.muted : ink_.text;
            if (turned) painter_.textUp(text, box_.x + x + face_.ascent(size_), box_.bottom() - y, face_, size_, color);
            else painter_.text(text, box_.x + x, box_.bottom() - y - face_.descent(size_), face_, size_, color);
        }

        // The element has a background of its own.
        void background(float, float, float) override {}

        void rule(Rule kind, float x0, float y0, float x1, float y1) override {
            painter_.fill(rect(x0, y0, x1, y1), kind == Rule::Grid ? ink_.grid : ink_.axis);
        }

        void key(size_t series, float x0, float y0, float x1, float y1) override { painter_.fill(rect(x0, y0, x1, y1), color(series), 1.f); }

        void line(size_t series, const std::vector<Vector2>& points, float width) override {
            std::vector<Vector2> shown;
            shown.reserve(points.size());
            for (const auto& p : points) shown.push_back(at(p));
            painter_.polyline(shown, width, color(series));
        }

        void dot(size_t series, const Vector2& where, float radius) override {
            const Vector2 c = at(where);
            const float halo = radius * 1.5f;
            painter_.fill({c.x - halo, c.y - halo, 2 * halo, 2 * halo}, color(series).withAlpha(0.3f), halo);
            painter_.fill({c.x - radius, c.y - radius, 2 * radius, 2 * radius}, color(series), radius);
        }

    private:
        Painter& painter_;
        Rect box_;
        const threepp::Plot& plot_;
        const FontFace& face_;
        float size_;
        Ink ink_;
        std::vector<std::pair<std::string, bool>> labels_;

        [[nodiscard]] Vector2 at(const Vector2& p) const { return {box_.x + p.x, box_.bottom() - p.y}; }
        [[nodiscard]] Rect rect(float x0, float y0, float x1, float y1) const { return {box_.x + x0, box_.bottom() - y1, x1 - x0, y1 - y0}; }
        [[nodiscard]] Rgba color(size_t series) const { return Rgba::fromColor(plot_.series()[series]->color()); }
    };

    Rgba variable(const ComputedStyle& style, std::string_view name, const Rgba& otherwise) {
        if (!style.variables) return otherwise;
        const auto it = style.variables->find(name);
        return it == style.variables->end() ? otherwise : Rgba::parse(it->second).value_or(otherwise);
    }

}// namespace

ui::Plot::Plot(const Options& options): Plot(threepp::Plot::create(options)) {}

ui::Plot::Plot(std::shared_ptr<threepp::Plot> plot): Element("plot"), plot_(std::move(plot)) {
    if (!plot_) throw std::invalid_argument("ui::Plot: no plot to show");
}

std::shared_ptr<ui::Plot::Series> ui::Plot::addSeries(const std::string& name, const std::optional<Color>& color) { return plot_->addSeries(name, color); }

Size ui::Plot::measure(float maxWidth) { return {std::min(maxWidth, plot_->options().width), plot_->options().height}; }

void ui::Plot::update(float) {
    if (const size_t now = plot_->version(); now != shown_) {
        shown_ = now;
        markForPaint();
    }
}

void ui::Plot::paint(Painter& painter, const Rect& content) {

    if (content.w < 1.f || content.h < 1.f) return;
    const auto& looks = style().looks;
    const float size = style().layout.fontSize;
    const Rgba muted = variable(style(), "--muted", looks.color.faded(0.7f));

    Options as = plot_->options();
    as.width = content.w;
    as.height = content.h;
    as.scale = 1.f;
    as.textHeight = font().ascent(size) + font().descent(size);

    PlotSurface surface(painter, content, *plot_, font(), size, {looks.color, muted, variable(style(), "--line", muted.faded(0.25f)), muted.faded(0.6f)});
    painter.pushClip(content);
    plot_->draw(surface, as);
    painter.popClip();
}

Sparkline::Sparkline(size_t capacity): Element("sparkline"), capacity_(std::max<size_t>(2, capacity)), across_(capacity_) {}

void Sparkline::push(float value) {
    if (values_.size() >= capacity_) values_.erase(values_.begin(), values_.begin() + static_cast<std::ptrdiff_t>(values_.size() - capacity_ + 1));
    values_.push_back(value);
    across_ = std::max(across_, values_.size());
    markForPaint();
}

void Sparkline::setValues(std::vector<float> values) {
    values_ = std::move(values);
    across_ = std::max<size_t>(2, values_.size());
    capacity_ = std::max(capacity_, across_);
    markForPaint();
}

void Sparkline::setRange(float min, float max) {
    fixed_ = true;
    min_ = min;
    max_ = max;
    markForPaint();
}

void Sparkline::paint(Painter& painter, const Rect& c) {

    if (c.w <= 0.f || c.h <= 0.f) return;
    const Rgba& color = style().looks.color;
    painter.fill({c.x, c.bottom() - 1.f, c.w, 1.f}, color.faded(0.35f));
    if (values_.size() < 2) return;

    float lo = min_, hi = max_;
    if (!fixed_) {
        lo = *std::ranges::min_element(values_);
        hi = *std::ranges::max_element(values_);
        const float room = std::max((hi - lo) * 0.08f, 1.0e-6f);
        lo -= room;
        hi += room;
    }
    std::vector<Vector2> points;
    points.reserve(values_.size());
    const float step = c.w / static_cast<float>(across_ - 1);
    // The newest is at the right edge.
    const float from = c.right() - step * static_cast<float>(values_.size() - 1);
    for (size_t i = 0; i < values_.size(); ++i) {
        const float t = hi > lo ? std::clamp((values_[i] - lo) / (hi - lo), 0.f, 1.f) : 0.5f;
        points.emplace_back(from + step * static_cast<float>(i), c.bottom() - 1.f - t * (c.h - 3.f));
    }
    painter.pushClip(c);
    painter.area(points, c.bottom() - 1.f, color.faded(0.30f), color.faded(0.02f));
    painter.polyline(points, 1.5f, color);
    painter.popClip();
}

Drawing::Drawing(std::function<void(Painter&, const Rect&)> draw): Element("drawing"), draw_(std::move(draw)) {}

void Drawing::paint(Painter& painter, const Rect& content) {
    if (draw_) draw_(painter, content);
}

// ---- Fields ------------------------------------------------------------------------------------------

void Fields::clear() {
    Element& rows = body();
    if (&rows == this) Element::clear();
    else rows.clear();
}

std::shared_ptr<Element> Fields::withNumber(const std::shared_ptr<Slider>& slider) {

    auto both = std::make_shared<Element>();
    both->setStyle("display: flex; align-items: center; gap: 8px; min-width: 106px");// in a narrow panel the name gives way
    slider->setStyle("flex: 1");
    both->append(slider);
    const auto number = std::make_shared<NumberField>();
    number->setStyle("min-width: 58px; flex-shrink: 0; text-align: right");
    both->append(number);

    // Not owned: they hold each other's place in the row, and one may be taken out.
    slider->ranged_ = [s = slider.get(), beside = std::weak_ptr<NumberField>(number)] {
        const auto n = beside.lock();
        if (!n) return;
        const float range = std::abs(s->max_ - s->min_);
        n->decimals_ = s->step_ > 0.f ? decimalsOf(s->step_) : range >= 1000.f ? 0 : range >= 100.f ? 1
                                                                                                    : range >= 1.f ? 2
                                                                                                                   : 4;
        n->step_ = s->step_ > 0.f ? s->step_ : std::pow(10.0, -n->decimals_);
        n->format_ = s->format_;
        // As wide as the widest it may say, from one end to the other: "0.0025", "2300.0" and
        // "7.00 m/s" need more room than "12.50". The same width all along, so it does not
        // jump while the slider is pulled.
        const auto text = [&](double v) { return n->format_ ? n->format_(v) : format(v, n->decimals_); };
        n->fits_ = {text(s->min_), text(s->max_), text(s->value_)};
        n->fitsWidth_ = -1.f;
        n->markForLayout();
        n->setRange(s->min_, s->max_);
        n->follow(s->value_);
        n->show();
    };
    slider->ranged_();
    const std::weak_ptr<Slider> other = slider;
    const auto last = std::make_shared<double>(slider->value());
    number->bind({[other, last] {
                      if (const auto s = other.lock()) *last = s->value();
                      return *last;
                  },
                  [other, last](double v) {
                      *last = v;
                      const auto s = other.lock();
                      if (!s) return;
                      // The edit is the number's. Out of range is only what Escape brings back.
                      const auto f = static_cast<float>(v);
                      if (f < std::min(s->min_, s->max_) || f > std::max(s->min_, s->max_)) s->put(f, false);
                      else s->take(f, false);
                  }});
    return both;
}

Element& Fields::row(const std::string& name, std::shared_ptr<Element> control) {
    auto& row = body().add<Element>("row");
    if (!name.empty()) row.add<Label>(name).addClass("ui-name");
    if (const auto slider = std::dynamic_pointer_cast<Slider>(control)) control = withNumber(slider);
    control->addClass("ui-control");
    row.setClass("ui-wide", dynamic_cast<VectorField*>(control.get()));// three need the room
    row.append(std::move(control));
    return row;
}

Slider& Fields::slider(const std::string& name, float& variable, float min, float max, float step) {
    auto control = std::make_shared<Slider>(min, max, variable, step);
    control->bind(variable);
    row(name, control);
    return *control;
}

Slider& Fields::slider(const std::string& name, float value, float min, float max, std::function<void(float)> onChange, float step) {
    auto control = std::make_shared<Slider>(min, max, value, step);
    if (onChange) control->onChange(std::move(onChange));
    row(name, control);
    return *control;
}

Slider& Fields::slider(const std::string& name, int& variable, int min, int max) {
    return slider(name, Binding<float>{[&variable] { return static_cast<float>(variable); }, [&variable](const float& v) { variable = static_cast<int>(std::lround(v)); }},
                  static_cast<float>(min), static_cast<float>(max), 1.f);
}

Slider& Fields::slider(const std::string& name, Binding<float> value, float min, float max, float step) {
    auto control = std::make_shared<Slider>(min, max, value.read(), step);
    control->bind(std::move(value));
    row(name, control);
    return *control;
}

NumberField& Fields::number(const std::string& name, float& variable, double step) {
    auto control = std::make_shared<NumberField>(variable, step);
    control->bind(variable);
    row(name, control);
    return *control;
}

NumberField& Fields::number(const std::string& name, int& variable) {
    auto control = std::make_shared<NumberField>(variable, 1.0);
    control->bind(variable);
    row(name, control);
    return *control;
}

VectorField& Fields::vector(const std::string& name, Vector3& variable, double step) { return vector(name, Binding(variable), step); }

VectorField& Fields::vector(const std::string& name, Binding<Vector3> value, double step) {
    auto control = std::make_shared<VectorField>(value.read(), step);
    control->bind(std::move(value));
    row(name, control);
    return *control;
}

Checkbox& Fields::checkbox(const std::string& name, bool& variable) {
    auto control = std::make_shared<Checkbox>("", variable);
    control->bind(variable);
    row(name, control);
    return *control;
}

Checkbox& Fields::checkbox(const std::string& name, bool value, std::function<void(bool)> onChange) {
    auto control = std::make_shared<Checkbox>("", value);
    if (onChange) control->onChange(std::move(onChange));
    row(name, control);
    return *control;
}

Select& Fields::select(const std::string& name, int& variable, std::vector<std::string> options) {
    auto control = std::make_shared<Select>(std::move(options), variable);
    control->bind(variable);
    row(name, control);
    return *control;
}

Select& Fields::select(const std::string& name, int index, std::vector<std::string> options, std::function<void(int)> onChange) {
    auto control = std::make_shared<Select>(std::move(options), index);
    if (onChange) control->onChange(std::move(onChange));
    row(name, control);
    return *control;
}

TextField& Fields::textField(const std::string& name, std::string& variable) {
    auto control = std::make_shared<TextField>(variable);
    control->bind(variable);
    row(name, control);
    return *control;
}

ColorField& Fields::color(const std::string& name, Color& variable) {
    auto control = std::make_shared<ColorField>(variable);
    control->bind(variable);
    row(name, control);
    return *control;
}

Button& Fields::button(const std::string& name, std::function<void()> onClick) {
    return body().add<Button>(name, std::move(onClick));
}

Label& Fields::value(const std::string& name, std::function<std::string()> text) {
    auto control = std::make_shared<Label>(std::move(text));
    row(name, control);
    return *control;
}

ui::Plot& Fields::plot(const ui::Plot::Options& options) { return body().add<ui::Plot>(options); }

Sparkline& Fields::sparkline(const std::string& name, size_t capacity) {
    if (!name.empty()) body().add<Label>(name).addClass("muted");
    return body().add<Sparkline>(capacity);
}

Label& Fields::label(const std::string& text) { return body().add<Label>(text); }

Element& Fields::separator() { return body().add<Element>("hr"); }

Section& Fields::section(const std::string& title, bool open) { return body().add<Section>(title, open); }

// ---- Panel, Section, Tabs --------------------------------------------------------------------------------

namespace {

    // An edge of a panel that can be pulled.
    class Grip: public Element {

    public:
        Grip(const char* name, int x, int y): Element("grip"), x_(x), y_(y) { addClass(name); }

        void paint(Painter& painter, const Rect& c) override {
            if (x_ == 0 || y_ == 0) return;
            const Rgba ink = style().looks.color.faded(is(Hover) || is(Active) ? 0.8f : 0.35f);
            for (const float d : {3.f, 7.f}) painter.line({c.right() - 3.f - d, c.bottom() - 3.f}, {c.right() - 3.f, c.bottom() - 3.f - d}, 1.f, ink);
        }

        void handle(InputEvent& event) override {
            if (event.target != this || !parent() || !parent()->parent()) return;
            if (event.type == InputEvent::Type::PointerDown && event.button == 0) {
                from_ = event.position;
                start_ = parent()->bounds();
                pulling_ = true;
            } else if (event.type == InputEvent::Type::PointerUp) {
                pulling_ = false;
            } else if (event.type == InputEvent::Type::PointerMove && pulling_) {
                pull({event.position.x - from_.x, event.position.y - from_.y});
            }
        }

    private:
        int x_, y_;// which way it pulls: -1, 0, 1
        bool pulling_{false};
        Vector2 from_;
        Rect start_;

        void pull(const Vector2& by) {
            constexpr float kLeastWidth = 140.f, kLeastHeight = 72.f;
            Element& panel = *parent();
            const Rect in = panel.parent()->bounds();
            Rect r = start_;
            if (x_ > 0) r.w = std::clamp(r.w + by.x, kLeastWidth, std::max(kLeastWidth, in.right() - r.x));
            if (x_ < 0) {
                r.w = std::clamp(r.w - by.x, kLeastWidth, std::max(kLeastWidth, start_.right() - in.x));
                r.x = start_.right() - r.w;
            }
            if (y_ > 0) r.h = std::clamp(r.h + by.y, kLeastHeight, std::max(kLeastHeight, in.bottom() - r.y));
            panel.setStyle("position: absolute; right:; bottom:; translate:; max-width: none; max-height: none");
            panel.setStyle("left", pixels(r.x - in.x));
            panel.setStyle("top", pixels(r.y - in.y));
            panel.setStyle("width", pixels(r.w));
            if (y_ != 0) panel.setStyle("height", pixels(r.h));
        }
    };

}// namespace

Panel::Panel(std::string title): Fields("panel") {
    title_ = &add<Label>(title).addClass("ui-title");
    title_->setVisible(!title.empty());
    body_ = &add<Element>().addClass("ui-body");
    if (title.empty()) body_->setStyle("padding-top: 12px");
    text_ = std::move(title);
}

Element& Panel::setText(std::string title) {
    title_->setText(title);
    title_->setVisible(!title.empty());
    body_->setStyle("padding-top", title.empty() ? "12px" : "");
    text_ = std::move(title);
    return *this;
}

Panel& Panel::setMovable(bool movable) {
    movable_ = movable;
    setClass("ui-movable", movable);
    return *this;
}

Panel& Panel::setResizable(bool resizable) {
    if (resizable == !grips_.empty()) return *this;
    if (resizable) {
        grips_ = {std::make_shared<Grip>("ui-left", -1, 0), std::make_shared<Grip>("ui-right", 1, 0),
                  std::make_shared<Grip>("ui-bottom", 0, 1), std::make_shared<Grip>("ui-corner", 1, 1)};
        for (const auto& grip : grips_) append(grip);
    } else {
        for (const auto& grip : grips_) grip->remove();
        grips_.clear();
    }
    return *this;
}

Panel& Panel::setCollapsible(bool collapsible) {
    collapsible_ = collapsible;
    if (!collapsible) setCollapsed(false);
    return *this;
}

bool Panel::floats() const {
    return parent() && parent()->type() == "root" && !title_->text().empty() && title_->visible();
}

bool Panel::movable() const { return movable_.value_or(floats()); }

bool Panel::collapsible() const { return collapsible_.value_or(floats()); }

bool Panel::hasArrow() const { return collapsible() && floats(); }

bool Panel::fromRight() const { return ownStyle("left") == "auto" && !ownStyle("right").empty(); }

bool Panel::fromBottom() const { return ownStyle("top") == "auto" && !ownStyle("bottom").empty(); }

namespace {

    // The part of a title that holds the arrow.
    constexpr float kArrowWidth = 26.f;

}// namespace

void Panel::setCollapsed(bool collapsed) {
    if (collapsed == collapsed_) return;
    collapsed_ = collapsed;
    body_->setVisible(!collapsed);
    setClass("ui-collapsed", collapsed);
    // Folded, it is as tall as its title, whatever height it was pulled to.
    if (collapsed) {
        for (const char* property : {"height", "flex", "flex-basis"}) {
            if (auto value = ownStyle(property); !value.empty()) folded_.push_back({property, std::move(value)});
            setStyle(property, "");
        }
    } else {
        for (const auto& d : folded_) setStyle(d.property, d.value);
        folded_.clear();
    }
}

void Panel::update(float dt) {

    Fields::update(dt);
    setClass("ui-movable", movable());
    setClass("ui-foldable", hasArrow());

    // Where the window has shrunk away from a panel the user has put somewhere,
    // the panel comes along.
    if ((!movable() && grips_.empty()) || !parent() || !style().layout.absolute) return;
    const Rect in = parent()->bounds(), box = bounds();
    if (in.w < 1.f || in.h < 1.f || box.w < 1.f) return;
    if (fromRight()) {
        if (box.right() < in.x + 39.f) setStyle("right", pixels(std::max(0.f, in.w - box.w)));
    } else if (!ownStyle("left").empty() && box.x > in.right() - 39.f) {
        setStyle("left", pixels(std::max(0.f, in.w - box.w)));
    }
    if (fromBottom()) {
        if (box.y < in.y) setStyle("bottom", pixels(std::max(0.f, in.h - box.h)));
    } else if (!ownStyle("top").empty() && box.y > in.bottom() - title_->bounds().h + 1.f) {
        setStyle("top", pixels(std::max(0.f, in.h - box.h)));
    }
}

bool Panel::onTitle(const Vector2& point) const {
    // In a tab it has none, and the bounds are those of when it had.
    return title_->visible() && title_->style().layout.display != Display::None && title_->bounds().contains(point);
}

void Panel::paint(Painter& painter, const Rect& content) {
    Fields::paint(painter, content);
    if (!hasArrow()) return;
    const Rect t = title_->bounds();
    chevron(painter, {t.x + 14.f, t.y + t.h * 0.5f}, !collapsed_, title_->style().looks.color.faded(0.7f));
}

void Panel::handle(InputEvent& event) {

    const auto onArrow = [&] {
        const Rect t = title_->bounds();
        return hasArrow() && onTitle(event.position) && event.position.x < t.x + kArrowWidth;
    };
    if (event.type == InputEvent::Type::DoubleClick && collapsible() && onTitle(event.position) && !onArrow()) {
        setCollapsed(!collapsed_);
    } else if (event.type == InputEvent::Type::PointerDown && event.button == 0 && onArrow()) {
        setCollapsed(!collapsed_);
        moving_ = false;
    } else if (event.type == InputEvent::Type::PointerDown && event.button == 0) {
        const Rect box = bounds();
        moving_ = movable() && (event.target == this || event.target == title_) && onTitle(event.position);
        dragged_ = false;
        pressed_ = event.position;
        grab_ = {event.position.x - box.x, event.position.y - box.y};
    } else if (event.type == InputEvent::Type::PointerMove && moving_ && is(Active) && parent()) {
        // A click whose hand shook a little leaves it where it was.
        if (!dragged_ && std::abs(event.position.x - pressed_.x) < 3.f && std::abs(event.position.y - pressed_.y) < 3.f) return;
        dragged_ = true;
        const Rect in = parent()->bounds(), box = bounds(), handle = title_->bounds();
        // Some of the title stays in reach.
        const float x = std::clamp(event.position.x - grab_.x - in.x, 40.f - box.w, std::max(0.f, in.w - 40.f));
        const float y = std::clamp(event.position.y - grab_.y - in.y, 0.f, std::max(0.f, in.h - handle.h));
        // It stays against the edges it was put against, so that it goes along when the window changes.
        const bool right = fromRight(), bottom = fromBottom();
        setStyle("position: absolute; translate:");
        setStyle("width", pixels(box.w));
        setStyle("left", right ? "auto" : pixels(x));
        setStyle("right", right ? pixels(in.w - x - box.w) : "");
        setStyle("top", bottom ? "auto" : pixels(y));
        setStyle("bottom", bottom ? pixels(in.h - y - box.h) : "");
    } else if (event.type == InputEvent::Type::PointerUp) {
        moving_ = false;
    }
}

namespace {

    class Header: public Element {
    public:
        Header(const std::string& title, Element& body): body_(body) {
            addClass("ui-header");
            text_ = title;
        }
        Size measure(float maxWidth) override {
            Size s = Element::measure(std::max(0.f, maxWidth - 16.f));
            return {s.w + 16.f, s.h};
        }
        void paint(Painter& painter, const Rect& c) override {
            chevron(painter, {c.x + 5.f, c.y + c.h * 0.5f}, body_.visible(), style().looks.color.faded(0.7f));
            paintText(painter, {c.x + 16.f, c.y, c.w - 16.f, c.h}, style().looks.color);
        }

    private:
        Element& body_;
    };

}// namespace

Section::Section(std::string title, bool open): Fields("section") {
    auto body = std::make_shared<Element>();
    body->addClass("ui-body");
    body_ = body.get();
    add<Header>(title, *body).onClick([this] { setOpen(!isOpen()); });
    append(std::move(body));
    body_->setVisible(open);
    text_ = std::move(title);
}

void Section::setOpen(bool open) { body_->setVisible(open); }

bool Section::isOpen() const { return body_->visible(); }

class Tabs::Tab: public Element {

public:
    Tab(const std::string& name, std::function<bool()> onClose): Element("tab") {
        setFocusable(true);
        if (!onClose) {
            text_ = name;
            return;
        }
        label_ = &add<Label>(name);
        add<Cross>().on(InputEvent::Type::Click, [this, onClose = std::move(onClose)](InputEvent& event) {
            event.stopPropagation();// it does not bring the page to the front
            const auto keep = shared_from_this();
            auto* tabs = dynamic_cast<Tabs*>(parent()->parent());
            const auto page = tabs->pageOf(*this);
            if (onClose() && page) tabs->removePage(*page);
        });
    }
    void mark(bool on) { setChecked(on); }
    void rename(const std::string& name) {
        if (label_) label_->setText(name);
        else setText(name);
    }
    void handle(InputEvent& event) override {
        if (!activates(event)) return;
        event.handled = true;
        InputEvent click{InputEvent::Type::Click};
        send(click);
    }

private:
    class Cross: public Element {
    public:
        Cross(): Element("cross") {}
        Size measure(float) override { return {10.f, 10.f}; }
        void paint(Painter& painter, const Rect& c) override {
            const Vector2 m = c.center();
            const Rgba& ink = style().looks.color;
            painter.line({m.x - 3.5f, m.y - 3.5f}, {m.x + 3.5f, m.y + 3.5f}, 1.3f, ink);
            painter.line({m.x - 3.5f, m.y + 3.5f}, {m.x + 3.5f, m.y - 3.5f}, 1.3f, ink);
        }
    };
    Label* label_{nullptr};
};

Tabs::Tabs(): Element("tabs") {
    bar_ = &add<Element>().addClass("ui-bar");
    pages_ = &add<Element>().addClass("ui-pages");
}

Fields& Tabs::addPage(const std::string& name) { return addPage(name, nullptr); }

Fields& Tabs::addPage(const std::string& name, std::function<bool()> onClose) {
    auto& page = pages_->add<Fields>("page");
    page.setVisible(false);
    auto& tab = bar_->add<Tab>(name, std::move(onClose));
    tab.onClick([this, &tab] {
        const auto& all = bar_->children();
        const auto index = static_cast<int>(std::ranges::find_if(all, [&](const auto& c) { return c.get() == &tab; }) - all.begin());
        if (index == selected_) return;
        select(index);
        changed();
    });
    if (selected_ < 0) select(0);
    return page;
}

int Tabs::count() const { return static_cast<int>(pages_->children().size()); }

int Tabs::indexOf(const Element& page) const {
    const auto& all = pages_->children();
    const auto it = std::ranges::find_if(all, [&](const auto& c) { return c.get() == &page; });
    return it == all.end() ? -1 : static_cast<int>(it - all.begin());
}

Element* Tabs::pageOf(const Element& tab) const {
    const auto& all = bar_->children();
    const auto it = std::ranges::find_if(all, [&](const auto& c) { return c.get() == &tab; });
    return it == all.end() ? nullptr : pages_->children()[static_cast<size_t>(it - all.begin())].get();
}

void Tabs::removePage(const Element& page) {
    const int index = indexOf(page);
    if (index < 0) return;
    const bool front = index == selected_;
    const auto tab = bar_->children()[index], gone = pages_->children()[index];
    tab->remove();
    gone->remove();
    if (index < selected_) --selected_;
    if (!front) return;
    selected_ = -1;
    if (count() > 0) select(std::min(index, count() - 1));
    changed();
}

void Tabs::clear() {
    bar_->clear();
    pages_->clear();
    selected_ = -1;
}

void Tabs::setPageName(const Element& page, const std::string& name) {
    if (const int index = indexOf(page); index >= 0) static_cast<Tab&>(*bar_->children()[index]).rename(name);
}

void Tabs::select(int index) {
    if (index < 0 || index >= count()) return;
    selected_ = index;
    for (int i = 0; i < count(); ++i) {
        pages_->children()[i]->setVisible(i == index);
        static_cast<Tab&>(*bar_->children()[i]).mark(i == index);
    }
}

Tabs& Tabs::onChange(std::function<void(int)> handler) {
    on(InputEvent::Type::Change, [this, handler = std::move(handler)](InputEvent& event) {
        if (event.target == this) handler(selected_);
    });
    return *this;
}
