// What a script shows over the picture (threepp.editor.show_text), as an element of
// a threepp::ui document: the editor's own, or the player's. The front end places
// it and calls update() every frame.

#ifndef THREEPP_EDITOR_SCRIPTHUD_HPP
#define THREEPP_EDITOR_SCRIPTHUD_HPP

#include "Scripting.hpp"

#include "threepp/ui/ui.hpp"

namespace threepp::editor {

    class ScriptHud {

    public:
        explicit ScriptHud(ui::Document& document) {

            document.addStyleSheet(R"css(
                hud { position: absolute; display: flex; flex-direction: column; align-items: center; pointer-events: none }
                hud > .box { display: flex; flex-direction: column; align-items: center; padding: 6px 18px 8px 18px;
                             border-radius: 8px; background: rgba(16, 19, 24, 0.55); color: white }
                hud .text { font-size: 26px; font-weight: bold }
                hud .note { font-size: 14px; color: rgba(255, 255, 255, 0.82) }
            )css");
            element_ = &document.add<ui::Element>("hud");
            auto& box = element_->add<ui::Element>();
            box.addClass("box");
            text_ = &box.add<ui::Label>("").addClass("text");
            note_ = &box.add<ui::Label>("").addClass("note");
            update();
        }

        void update() {

            const auto& shown = scripting::shownText();
            element_->setStyle("display", shown.text.empty() && shown.note.empty() ? "none" : "flex");
            text_->setText(shown.text);
            text_->setStyle("display", shown.text.empty() ? "none" : "block");
            note_->setText(shown.note);
            note_->setStyle("display", shown.note.empty() ? "none" : "block");
        }

        // Across the top of which its box stands in the middle.
        [[nodiscard]] ui::Element& element() { return *element_; }

    private:
        ui::Element* element_;
        ui::Element* text_;
        ui::Element* note_;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_SCRIPTHUD_HPP
