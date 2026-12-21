// What the editor draws with threepp::ui (the menus, the hierarchy), next to the
// panels that are ImGui's, in one window and with one pointer and one keyboard.

#include "EditorApp.hpp"
#include "EditorTheme.hpp"
#include "PanelLayout.hpp"

#ifdef THREEPP_EDITOR_WITH_PYTHON
#include "ScriptHud.hpp"
#endif

#include "threepp/extras/imgui/ImguiContext.hpp"

#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <string>

using namespace threepp;
using namespace threepp::editor;

namespace {

    bool imguiPopupIsOpen() {
        return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    }

}// namespace

void EditorApp::buildNativeUi() {

    native_ = std::make_unique<ui::Document>(canvas_);
    native_->addStyleSheet(theme::nativeStyle());
    // A menu hangs over the panels that are ImGui's, and so does a dialog.
    native_->setPopupsApart(true);
    fileBrowser_.setDocument(*native_);

#ifdef THREEPP_EDITOR_WITH_PYTHON
    // First, so that everything else is in front of it.
    scriptHud_ = std::make_shared<ScriptHud>(*native_);
#endif
    buildMenuBar();
    buildHierarchy();
}

float EditorApp::toNative() const {

    return ImGui::GetIO().DisplayFramebufferScale.x / native_->scale();
}

void EditorApp::placeNative(ui::Element& element, float x, float y, float width, float height) const {

    const auto px = [by = toNative()](float v) { return std::to_string(v * by) + "px"; };
    element.setStyle("left", px(x));
    element.setStyle("top", px(y));
    element.setStyle("width", px(width));
    element.setStyle("height", px(height));
}

void EditorApp::renderNativeUi() {

    // Before the first ImGui frame there is no layout to stand in.
    if (menuHeight_ <= 0.f) return;

    updateMenuBar();
    updateHierarchy();
#ifdef THREEPP_EDITOR_WITH_PYTHON
    // Under the Play buttons, in the part of the window the panels leave free.
    scriptHud_->update();
    placeNative(scriptHud_->element(), hierarchyPx(), menuHeight_ + 64.f * contentScale_,
                std::max(static_cast<float>(canvas_.size().width()) - hierarchyPx() - inspectorPx(), 1.f), 100.f * contentScale_);
#endif
    native_->render(*renderer_);
}

void EditorApp::hostNative(const char* id, float x, float y, float width, float height) {

    const auto* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos({viewport->Pos.x + x, viewport->Pos.y + y});
    ImGui::SetNextWindowSize({width, height});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, {1.f, 1.f});// it would be 32 by 32 at least
    if (ImGui::Begin(id, nullptr, layout::barFlags | ImGuiWindowFlags_NoBackground)) {
        nativeHovered_ |= ImGui::IsWindowHovered();
    }
    ImGui::End();
    ImGui::PopStyleVar();
}

bool EditorApp::nativeOwnsMouse() const {

    // All of it while a menu is open: a press beside the menu closes it. And while a
    // dialog is up, which keeps everything else from being used.
    if (native_->holdsPointer() || native_->popup() || native_->dialog()) return true;
    // Not wantsPointer(): a menu of ImGui's that has come up over a row since is in
    // front of it.
    const auto& mouse = canvas_.mousePosition();
    return nativeHovered_ && native_->elementAt({mouse.x * toNative(), mouse.y * toNative()});
}

void EditorApp::shareInputWithNativeUi() {

    // Something of ImGui's has come up, a message say: the menu makes way.
    if (native_->popup() && imguiPopupIsOpen()) native_->closePopup();

    // Until the button is let go of, too, that was pressed beside the menu. The right
    // one opens the next menu then, if it is over the viewport. A dialog, a file
    // dialog say, is in front of everything as a menu is.
    const bool menu = native_->popup() || native_->dialog() ||
                      (nativeMenuShown_ && native_->holdsPointer() && !ImGui::IsMouseDown(ImGuiMouseButton_Right));
    nativeMenuShown_ = menu;
    if (menu) {
        // ImGui hears the same presses. Over everything and without any content,
        // this window is what they are on.
        const auto* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->Pos);
        ImGui::SetNextWindowSize(viewport->Size);
        ImGui::Begin("##nativeMenu", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBackground |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav);
        ImGui::End();
    }

    // Something of ImGui's has come over the panel, or the pointer has gone: no row
    // is under the pointer any more, whether that moves or not.
    if (!nativeHovered_ && !menu && !native_->holdsPointer()) native_->pointerLeave();

    // A press on one of ImGui's panels takes the keyboard from this one, as it
    // would from another of its own. (One in the viewport the document sees.)
    if (native_->focused() && !nativeHovered_ && !menu && !native_->holdsPointer() && ImGui::IsAnyMouseDown()) {
        native_->focus(nullptr);
    }
    nativeHadKeys_ = native_->wantsKeyboard();
}

bool EditorApp::keysAreTaken() const {

    // Panels keep keyboard focus after a click (selecting in the hierarchy
    // does it), and WantCaptureKeyboard stays true the whole time — gating on
    // it made every shortcut dead until the viewport was clicked again. Only
    // real text entry and open popups may swallow the keys.
    //
    // The Escape that has just closed a menu was the menu's: by the time this
    // is asked, the menu is gone.
    return ImGui::GetIO().WantTextInput || native_->wantsKeyboard() || nativeHadKeys_ ||
           imguiPopupIsOpen() || fileBrowser_.isOpen();
}
