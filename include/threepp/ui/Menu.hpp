// Menus and dialogs.
//
//   auto& bar = ui.add<ui::MenuBar>();
//   bar.menu("File", [&](ui::Menu& m) {
//       m.item("Open...", [&] { open(); }, "Ctrl+O");
//       m.submenu("Open recent", [&](ui::Menu& m) {
//           for (const auto& f : recent) m.item(f, [&, f] { open(f); });
//       });
//       m.separator();
//       m.item("Save", [&] { save(); }, "Ctrl+S").setDisabled(!changed);
//       m.check("Show grid", grid);
//   });
//
// A menu is filled each time it opens, so it says what is so at that moment.
// Element::setContextMenu takes the same kind of function.

#ifndef THREEPP_UI_MENU_HPP
#define THREEPP_UI_MENU_HPP

#include "threepp/ui/Widgets.hpp"

#include <functional>
#include <memory>
#include <string>

namespace threepp::ui {

    class Menu;

    // A line of a Menu. Type "item", as `menu > item` in a stylesheet.
    class MenuItem: public Element {

    public:
        MenuItem(std::string text, std::string shortcut);

        // A tick in front of it.
        MenuItem& setTicked(bool ticked);
        MenuItem& setIcon(std::shared_ptr<Svg> icon);

        Element& setText(std::string text) override;
        void clear() override {}// its parts stay

    private:
        friend class Menu;

        Element *mark_, *label_;
        std::function<void()> chosen_;
        std::function<void(Menu&)> fill_;// of the menu it opens
        bool opens_{false}, ticked_{false};
    };

    class Menu: public Element {

    public:
        Menu();

        // The shortcut is only shown: the keys are the application's to listen to.
        MenuItem& item(const std::string& text, std::function<void()> onClick, const std::string& shortcut = "");
        // Turned on and off by a click.
        MenuItem& check(const std::string& text, bool& variable, const std::string& shortcut = "");
        MenuItem& check(const std::string& text, bool ticked, std::function<void(bool)> onChange, const std::string& shortcut = "");
        // Opens another menu next to it.
        MenuItem& submenu(const std::string& text, std::function<void(Menu&)> fill);
        void separator();

        // The arrows, Enter and the letters an item begins with.
        void handle(InputEvent& event) override;
        void update(float dt) override;

    private:
        std::weak_ptr<Element> current_;// the one the pointer or the arrows are at
        float restedFor_{0.f};
        bool settled_{true};// what is open next to it belongs to the current one

        [[nodiscard]] MenuItem* current() const;
        void setCurrent(MenuItem* item, bool byKeyboard);
        void step(int direction);
        void open(MenuItem& item, bool byKeyboard);
        void choose(MenuItem& item);
        // The pointer is in this menu, so it is what the ones before it are at.
        void hold();
    };

    // The menus at the top of a window. Whatever else is added stands after them.
    class MenuBar: public Element {

    public:
        MenuBar();

        // Opened by a press, and while one is open by passing over it.
        Element& menu(const std::string& title, std::function<void(Menu&)> fill);
    };

    // A window that keeps everything else from being used until it is answered:
    //
    //   auto& d = ui.openDialog("Unsaved changes");
    //   d.label("Save the changes to scene.json?");
    //   d.action("Save", [&] { save(); }, true);
    //   d.action("Discard", [&] { discard(); });
    //   d.action("Cancel");
    class Dialog: public Panel {

    public:
        explicit Dialog(std::string title = "");

        // A button at the foot, which closes the dialog and then calls. Enter presses
        // the one that is `primary`.
        Button& action(const std::string& text, std::function<void()> onClick = {}, bool primary = false);
        // Called when Escape closes it.
        Dialog& onCancel(std::function<void()> handler);

        void close();

        void update(float dt) override;

    protected:
        // The row of buttons at the foot, made when first asked for.
        Element& foot();
        // The button Enter presses, for one that does not close the dialog.
        void setPrimary(Element& button);

    private:
        friend class Document;

        Element* foot_{nullptr};
        std::weak_ptr<Element> primary_;
        std::function<void()> cancel_;
        std::weak_ptr<Element> seenIn_;// the opening that has given it the keyboard

        // Enter and Escape, where nothing in it wanted them.
        bool answer(Key key);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_MENU_HPP
