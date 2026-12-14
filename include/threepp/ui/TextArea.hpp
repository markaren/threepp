// Text of many lines to type in.

#ifndef THREEPP_UI_TEXTAREA_HPP
#define THREEPP_UI_TEXTAREA_HPP

#include "threepp/ui/TextInput.hpp"

#include <functional>
#include <string>
#include <vector>

namespace threepp::ui {

    // Type "textarea". Only the lines that are seen are drawn, so a long text costs
    // no more than a short one.
    class TextArea: public TextInput {

    public:
        explicit TextArea(std::string text = "", std::string placeholder = "");

        // For a program: a font of one width, numbered lines that are not broken,
        // Tab to indent, and a new line that begins where the one above does.
        TextArea& setCode(bool code = true);

        // The caret stays where it was, as far as the new text goes.
        Element& setText(std::string text) override;
        void clear() override { setText(""); }
        TextArea& bind(std::string& variable) { return bind(Binding(variable)); }
        TextArea& bind(Binding<std::string> value);
        TextArea& onChange(std::function<void(const std::string&)> handler);

        // From 0: where the caret is, and how many there are.
        [[nodiscard]] size_t line() const;
        [[nodiscard]] size_t column() const;
        [[nodiscard]] size_t lineCount() const;
        // Puts the caret at the start of a line and shows it.
        void goToLine(size_t line);
        // Marks a line, where an error is say; below 0: none.
        void setMarkedLine(int line);

        void handle(InputEvent& event) override;
        void update(float dt) override;

    protected:
        [[nodiscard]] std::string accepted(const std::string& text) const override;
        [[nodiscard]] size_t indexAt(const Vector2& position) const override;
        [[nodiscard]] size_t lineBegin(size_t index) const override;
        [[nodiscard]] size_t lineEnd(size_t index) const override;
        void caretMoved() override;

    private:
        class Page;
        friend class Page;

        // As it is shown: a line of the text, or a part of one that was broken.
        struct Row {
            size_t begin, end;
            size_t number;// of the line in the text
        };

        Page* page_;
        bool code_{false};
        int marked_{-1};
        bool reveal_{false};
        float goal_{-1.f};// where Up and Down keep to, across
        float scrollX_{0.f};

        mutable std::vector<Row> rows_;
        mutable std::string laidOut_;// the text they are of
        mutable float laidOutWidth_{-1.f}, laidOutSize_{0.f};
        mutable float widest_{0.f};

        // Those for the width it has, or for another one.
        const std::vector<Row>& rows(float width = -1.f) const;
        [[nodiscard]] size_t rowOf(size_t index) const;
        [[nodiscard]] float lineHeight() const;
        [[nodiscard]] float gutter() const;// the line numbers'
        [[nodiscard]] float advance(char32_t c) const;
        [[nodiscard]] float widthOf(size_t from, size_t to) const;
        [[nodiscard]] size_t indexIn(const Row& row, float x) const;
        void moveRows(int by, bool select);
        void indent(bool out);
        void newLine();
    };

}// namespace threepp::ui

#endif//THREEPP_UI_TEXTAREA_HPP
