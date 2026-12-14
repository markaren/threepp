
#include "threepp/ui/TextInput.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/FontFace.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constexpr size_t kMostSteps = 400;

    std::string utf8(char32_t c) {
        std::string s;
        if (c < 0x80) s += static_cast<char>(c);
        else if (c < 0x800) {
            s += static_cast<char>(0xC0 | c >> 6);
            s += static_cast<char>(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            s += static_cast<char>(0xE0 | c >> 12);
            s += static_cast<char>(0x80 | (c >> 6 & 0x3F));
            s += static_cast<char>(0x80 | (c & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | c >> 18);
            s += static_cast<char>(0x80 | (c >> 12 & 0x3F));
            s += static_cast<char>(0x80 | (c >> 6 & 0x3F));
            s += static_cast<char>(0x80 | (c & 0x3F));
        }
        return s;
    }

    // What a word is made of, what stands between words, and what is neither.
    enum class Kind { Space,
                      Word,
                      Sign };

    Kind kindOf(char c) {
        const auto u = static_cast<unsigned char>(c);
        if (c == ' ' || c == '\t' || c == '\n') return Kind::Space;
        return u >= 0x80 || std::isalnum(u) || c == '_' ? Kind::Word : Kind::Sign;
    }

}// namespace

TextInput::TextInput(std::string type, std::string text, std::string placeholder)
    : Element(std::move(type)), placeholder_(std::move(placeholder)) {
    text_ = std::move(text);
    caret_ = mark_ = text_.size();
    setFocusable(true);
}

Element& TextInput::setText(std::string text) {
    if (text == text_) return *this;
    text_ = std::move(text);
    caret_ = mark_ = text_.size();
    steps_.clear();
    done_ = 0;
    caretMoved();
    markForPaint();
    return *this;
}

void TextInput::setPlaceholder(std::string placeholder) {
    placeholder_ = std::move(placeholder);
    markForPaint();
}

void TextInput::selectAll() { select(0, text_.size()); }

void TextInput::select(size_t from, size_t to) {
    mark_ = std::min(from, text_.size());
    moveTo(std::min(to, text_.size()), true);
}

std::string TextInput::selectedText() const {
    const size_t from = std::min(caret_, mark_);
    return text_.substr(from, std::max(caret_, mark_) - from);
}

float TextInput::minContentWidth() { return 0.f; }

size_t TextInput::previous(size_t index, bool word) const {
    const auto back = [&](size_t i) {
        if (i > 0) --i;
        while (i > 0 && (static_cast<unsigned char>(text_[i]) & 0xC0) == 0x80) --i;
        return i;
    };
    if (!word) return back(index);
    // Not past the beginning of a line, unless it stands there already.
    if (index > 0 && text_[index - 1] == '\n') return index - 1;
    while (index > 0 && kindOf(text_[index - 1]) == Kind::Space && text_[index - 1] != '\n') --index;
    if (index == 0 || text_[index - 1] == '\n') return index;
    const Kind kind = kindOf(text_[index - 1]);
    while (index > 0 && kindOf(text_[index - 1]) == kind) --index;
    return index;
}

size_t TextInput::next(size_t index, bool word) const {
    if (index >= text_.size()) return text_.size();
    if (!word) {
        nextCodePoint(text_, index);
        return index;
    }
    if (text_[index] == '\n') return index + 1;
    const Kind kind = kindOf(text_[index]);
    while (index < text_.size() && kind != Kind::Space && kindOf(text_[index]) == kind) ++index;
    while (index < text_.size() && kindOf(text_[index]) == Kind::Space && text_[index] != '\n') ++index;
    return index;
}

void TextInput::moveTo(size_t index, bool select) {
    caret_ = index;
    if (!select) mark_ = index;
    blink_ = 0.f;
    apart_ = true;
    caretMoved();
    markForPaint();
}

bool TextInput::caretShown() const { return is(Focused) && std::fmod(blink_, 1.f) < 0.5f; }

void TextInput::announce() {
    if (bound_.write) bound_.write(text_);
    edited();
    changed();
    if (!is(Focused)) endEdit();// the program's: no Enter or Blur will come
}

void TextInput::replace(size_t from, size_t to, const std::string& with, bool typed) {

    if (readOnly_ || (with.empty() && from == to)) return;
    beginEdit();

    Step step{from, text_.substr(from, to - from), with, caret_, mark_, typed};
    steps_.resize(done_);
    Step* last = steps_.empty() ? nullptr : &steps_.back();
    const bool joins = typed && !apart_ && last && last->typed && from == to && last->at + last->inserted.size() == from &&
                       !(kindOf(last->inserted.back()) == Kind::Space && kindOf(with.front()) != Kind::Space);
    if (joins) last->inserted += with;
    else {
        if (steps_.size() >= kMostSteps) steps_.erase(steps_.begin());
        steps_.push_back(std::move(step));
    }
    done_ = steps_.size();

    text_.replace(from, to - from, with);
    moveTo(from + with.size(), false);
    apart_ = !typed;
    announce();
}

void TextInput::insert(const std::string& text) {
    replace(std::min(caret_, mark_), std::max(caret_, mark_), accepted(text));
}

bool TextInput::undo() {
    if (done_ == 0 || readOnly_) return false;
    beginEdit();
    const Step& step = steps_[--done_];
    text_.replace(step.at, step.inserted.size(), step.removed);
    mark_ = step.mark;
    moveTo(step.caret, true);
    announce();
    return true;
}

bool TextInput::redo() {
    if (done_ >= steps_.size() || readOnly_) return false;
    beginEdit();
    const Step& step = steps_[done_++];
    text_.replace(step.at, step.removed.size(), step.inserted);
    moveTo(step.at + step.inserted.size(), false);
    announce();
    return true;
}

std::string TextInput::accepted(const std::string& text) const {
    std::string out = text;
    std::erase_if(out, [](char c) { return static_cast<unsigned char>(c) < 0x20; });
    return out;
}

void TextInput::handle(InputEvent& event) {

    const size_t from = std::min(caret_, mark_), to = std::max(caret_, mark_);
    switch (event.type) {
        case InputEvent::Type::PointerDown:
            if (event.button == 0) moveTo(indexAt(event.position), (event.mods & InputEvent::Shift) != 0);
            break;
        case InputEvent::Type::PointerMove:
            if (is(Active)) moveTo(indexAt(event.position), true);
            break;
        case InputEvent::Type::DoubleClick: {
            size_t a = indexAt(event.position), b = a;
            if (text_.empty()) break;
            const Kind kind = kindOf(text_[std::min(a, text_.size() - 1)]);
            while (a > 0 && kindOf(text_[a - 1]) == kind && text_[a - 1] != '\n') --a;
            while (b < text_.size() && kindOf(text_[b]) == kind && text_[b] != '\n') ++b;
            select(a, b);
            break;
        }
        case InputEvent::Type::Text:
            if (event.character >= 0x20 && event.character != 0x7F) replace(from, to, utf8(event.character), true);
            break;
        case InputEvent::Type::Blur:
            mark_ = caret_;
            apart_ = true;
            markForPaint();
            endEdit();
            break;
        case InputEvent::Type::KeyDown: {
            // With Alt it is AltGr, which types a letter.
            const bool control = (event.mods & (InputEvent::Control | InputEvent::Super)) != 0 && (event.mods & InputEvent::Alt) == 0;
            const bool shift = (event.mods & InputEvent::Shift) != 0;
            event.handled = true;
            if (event.key == Key::LEFT) moveTo(from != to && !shift ? from : previous(caret_, control), shift);
            else if (event.key == Key::RIGHT) moveTo(from != to && !shift ? to : next(caret_, control), shift);
            else if (event.key == Key::HOME) moveTo(control ? 0 : lineBegin(caret_), shift);
            else if (event.key == Key::END) moveTo(control ? text_.size() : lineEnd(caret_), shift);
            else if (event.key == Key::BACKSPACE) replace(from == to ? previous(caret_, control) : from, to, "");
            else if (event.key == Key::DEL) replace(from, from == to ? next(caret_, control) : to, "");
            else if (control && event.key == Key::A) selectAll();
            else if (control && event.key == Key::Z) shift ? redo() : undo();
            else if (control && event.key == Key::Y) redo();
            else if (control && (event.key == Key::C || event.key == Key::X)) {
                if (from != to && document()) {
                    // What could not be copied is not cut either, or it would be lost.
                    if (document()->setClipboard(selectedText()) && event.key == Key::X) replace(from, to, "");
                }
            } else if (control && event.key == Key::V) {
                // Without text in it, a picture say, what is selected stays.
                if (const std::string text = document() ? document()->clipboard() : ""; !text.empty()) insert(text);
            } else {
                event.handled = false;
            }
            break;
        }
        default: break;
    }
}

void TextInput::update(float dt) {
    // While it is being typed in, what it is bound to has what was typed.
    if (bound_.read) {
        if (std::string now = bound_.read(); now != text_) {
            size_t at = std::min(caret_, now.size());
            while (at > 0 && at < now.size() && (static_cast<unsigned char>(now[at]) & 0xC0) == 0x80) --at;
            setText(std::move(now));
            if (is(Focused)) moveTo(at, false);// it may have made something else of what was typed
        }
    }
    if (!is(Focused)) return;
    const bool before = std::fmod(blink_, 1.f) < 0.5f;
    blink_ += dt;
    if (before != (std::fmod(blink_, 1.f) < 0.5f)) markForPaint();
}
