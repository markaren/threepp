// What a line of text to type in (TextField) and a whole page of it (TextArea) have in
// common: the caret, the selection, the clipboard, undo, and the keys for them.

#ifndef THREEPP_UI_TEXTINPUT_HPP
#define THREEPP_UI_TEXTINPUT_HPP

#include "threepp/ui/Binding.hpp"
#include "threepp/ui/Element.hpp"

#include <functional>
#include <string>
#include <vector>

namespace threepp::ui {

    class TextInput: public Element {

    public:
        // From the program: what could be undone is forgotten, and no handler called.
        Element& setText(std::string text) override;
        void setPlaceholder(std::string placeholder);
        // Can be selected and copied, and not changed.
        void setReadOnly(bool readOnly) { readOnly_ = readOnly; }

        void selectAll();
        // In bytes of the text; the caret goes to `to`.
        void select(size_t from, size_t to);
        [[nodiscard]] size_t caret() const { return caret_; }
        [[nodiscard]] std::string selectedText() const;

        // Puts it in place of the selection, as if it had been typed.
        void insert(const std::string& text);
        // Return whether there was something.
        bool undo();
        bool redo();

        float minContentWidth() override;
        void handle(InputEvent& event) override;
        void update(float dt) override;
        [[nodiscard]] bool takesText() const override { return true; }

    protected:
        TextInput(std::string type, std::string text, std::string placeholder);

        std::string placeholder_;
        Binding<std::string> bound_;
        size_t caret_{0}, mark_{0};// bytes; the selection lies between them
        float blink_{0.f};
        bool readOnly_{false};

        // The user's edit, before it is announced.
        virtual void edited() {}
        // What a pasted or typed text becomes.
        [[nodiscard]] virtual std::string accepted(const std::string& text) const;
        // The place in the text nearest to a point in the document.
        [[nodiscard]] virtual size_t indexAt(const Vector2& position) const = 0;
        [[nodiscard]] virtual size_t lineBegin(size_t) const { return 0; }
        [[nodiscard]] virtual size_t lineEnd(size_t) const { return text_.size(); }
        // The caret has moved.
        virtual void caretMoved() {}

        void moveTo(size_t index, bool select);
        void replace(size_t from, size_t to, const std::string& with, bool typed = false);
        [[nodiscard]] size_t previous(size_t index, bool word) const;
        [[nodiscard]] size_t next(size_t index, bool word) const;
        [[nodiscard]] bool caretShown() const;

    private:
        struct Step {
            size_t at;
            std::string removed, inserted;
            size_t caret, mark;// before it
            bool typed;        // more of the same word joins it
        };
        std::vector<Step> steps_;
        size_t done_{0};// of them; those behind have been undone
        bool apart_{true};// the next typing is a step of its own

        void announce();
    };

}// namespace threepp::ui

#endif//THREEPP_UI_TEXTINPUT_HPP
