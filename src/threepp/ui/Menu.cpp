
#include "threepp/ui/Menu.hpp"

#include "threepp/ui/Document.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <vector>

using namespace threepp;
using namespace threepp::ui;

namespace {

    // Passing over an item on the way to the menu next to another one does not
    // close that menu.
    constexpr float kRest = 0.16f;// seconds

}// namespace

// ---- MenuItem ------------------------------------------------------------------------------

namespace {

    // The tick, icon or nothing in front of an item; the arrow behind one that opens.
    class Sign: public Element {
    public:
        enum Kind { None,
                    Tick,
                    Arrow };
        explicit Sign(Kind kind): Element("sign"), kind_(kind) {}
        void set(Kind kind) {
            kind_ = kind;
            markForPaint();
        }
        Size measure(float) override { return {14.f, 14.f}; }
        void paint(Painter& painter, const Rect& c) override {
            const Rgba& ink = style().looks.color;
            const float x = c.x + c.w * 0.5f, y = c.y + c.h * 0.5f;
            if (kind_ == Tick) painter.polyline({{x - 5.f, y}, {x - 1.5f, y + 3.5f}, {x + 5.f, y - 4.f}}, 1.6f, ink);
            else if (kind_ == Arrow) painter.polyline({{x, y - 3.5f}, {x + 3.5f, y}, {x, y + 3.5f}}, 1.5f, ink);
        }

    private:
        Kind kind_;
    };

}// namespace

MenuItem::MenuItem(std::string text, std::string shortcut): Element("item") {
    mark_ = &add<Sign>(Sign::None).addClass("ui-mark");
    label_ = &add<Label>(text).addClass("ui-label");
    if (!shortcut.empty()) add<Label>(std::move(shortcut)).addClass("ui-shortcut");
    text_ = std::move(text);
}

MenuItem& MenuItem::setTicked(bool ticked) {
    ticked_ = ticked;
    if (auto* sign = dynamic_cast<Sign*>(mark_)) sign->set(ticked ? Sign::Tick : Sign::None);
    return *this;
}

MenuItem& MenuItem::setIcon(std::shared_ptr<Svg> icon) {
    mark_->remove();
    auto picture = std::make_shared<ImageView>(std::move(icon));
    picture->setStyle("width: 14px; height: 14px");
    mark_ = picture.get();
    mark_->addClass("ui-mark");
    insert(0, std::move(picture));
    return *this;
}

Element& MenuItem::setText(std::string text) {
    label_->setText(text);
    text_ = std::move(text);
    return *this;
}

// ---- Menu -----------------------------------------------------------------------------------

Menu::Menu(): Element("menu") {}

MenuItem& Menu::item(const std::string& text, std::function<void()> onClick, const std::string& shortcut) {
    auto& item = add<MenuItem>(text, shortcut);
    item.chosen_ = std::move(onClick);
    return item;
}

MenuItem& Menu::check(const std::string& text, bool& variable, const std::string& shortcut) {
    return check(text, variable, [&variable](bool on) { variable = on; }, shortcut);
}

MenuItem& Menu::check(const std::string& text, bool ticked, std::function<void(bool)> onChange, const std::string& shortcut) {
    auto& made = item(text, [ticked, onChange = std::move(onChange)] {
        if (onChange) onChange(!ticked); }, shortcut);
    return made.setTicked(ticked);
}

MenuItem& Menu::submenu(const std::string& text, std::function<void(Menu&)> fill) {
    auto& item = add<MenuItem>(text, "");
    item.add<Sign>(Sign::Arrow).addClass("ui-arrow");
    item.opens_ = true;
    item.fill_ = std::move(fill);
    return item;
}

void Menu::separator() {
    if (!children().empty()) add<Element>("hr");
}

MenuItem* Menu::current() const {
    const auto item = current_.lock();
    return item && item->parent() == this ? static_cast<MenuItem*>(item.get()) : nullptr;
}

void Menu::setCurrent(MenuItem* item, bool byKeyboard) {
    if (item == current()) return;
    if (auto* before = current()) before->removeClass("ui-current");
    current_.reset();
    if (item) {
        item->addClass("ui-current");
        current_ = item->weak_from_this();
        if (byKeyboard) item->scrollIntoView();
    }
    restedFor_ = 0.f;
    settled_ = false;
}

void Menu::step(int direction) {
    std::vector<MenuItem*> stops;
    for (const auto& c : children()) {
        auto* item = dynamic_cast<MenuItem*>(c.get());
        if (item && item->visible() && !item->disabled()) stops.push_back(item);
    }
    if (stops.empty()) return;
    const auto n = static_cast<int>(stops.size());
    const auto it = std::ranges::find(stops, current());
    const int at = it == stops.end() ? (direction > 0 ? -1 : 0) : static_cast<int>(it - stops.begin());
    setCurrent(stops[((at + direction) % n + n) % n], true);
}

void Menu::open(MenuItem& item, bool byKeyboard) {

    Document* ui = document();
    if (!ui || !item.opens_ || item.disabled()) return;
    setCurrent(&item, byKeyboard);
    settled_ = true;
    if (auto* there = dynamic_cast<Menu*>(ui->popupOf(item))) {
        if (byKeyboard && !there->current()) there->step(1);
        return;
    }
    auto menu = std::make_shared<Menu>();
    if (item.fill_) item.fill_(*menu);
    if (menu->children().empty()) menu->item("Nothing here", {}).setDisabled(true);
    if (byKeyboard) menu->step(1);
    ui->openPopup(std::move(menu), item, Document::PopupSide::Beside);
}

void Menu::choose(MenuItem& item) {
    if (item.disabled()) return;
    if (item.opens_) {
        open(item, false);
        return;
    }
    // The menu goes first, and the item with it: what is chosen may open a dialog.
    const auto chosen = item.chosen_;
    if (document()) document()->closePopup();
    if (chosen) chosen();
}

void Menu::hold() {
    auto* owner = document() ? dynamic_cast<MenuItem*>(document()->popupOwner(*this)) : nullptr;
    auto* outer = owner ? dynamic_cast<Menu*>(owner->parent()) : nullptr;
    if (!outer) return;
    outer->setCurrent(owner, false);
    outer->settled_ = true;
    outer->hold();
}

void Menu::handle(InputEvent& event) {

    const auto itemOf = [this](Element* e) -> MenuItem* {
        while (e && e->parent() != this) e = e->parent();
        return dynamic_cast<MenuItem*>(e);
    };
    switch (event.type) {
        case InputEvent::Type::PointerMove:
            if (auto* item = itemOf(event.target)) setCurrent(item, false);
            hold();
            break;
        case InputEvent::Type::Click:
            if (auto* item = itemOf(event.target)) choose(*item);
            break;
        case InputEvent::Type::KeyDown: {
            event.handled = true;
            auto* item = current();
            if (event.key == Key::DOWN) step(1);
            else if (event.key == Key::UP) step(-1);
            else if (event.key == Key::RIGHT && item && item->opens_) open(*item, true);
            else if (event.key == Key::LEFT && document() && document()->popup() == this) {
                // Back to the item that opened it; the first menu stays.
                Element* owner = document()->popupOwner(*this);
                if (dynamic_cast<MenuItem*>(owner)) document()->closePopupsOf(*owner);
            } else if ((event.key == Key::ENTER || event.key == Key::SPACE) && item) {
                if (item->opens_) open(*item, true);
                else choose(*item);
            } else if (event.key >= Key::A && event.key <= Key::Z && !event.mods) {
                // The next one that begins with the letter.
                const char letter = static_cast<char>('a' + (static_cast<int>(event.key) - static_cast<int>(Key::A)));
                const auto& all = children();
                const auto here = std::ranges::find_if(all, [&](const auto& c) { return c.get() == item; });
                const size_t from = here == all.end() ? all.size() - 1 : static_cast<size_t>(here - all.begin());
                for (size_t i = 1; i <= all.size(); ++i) {
                    auto* next = dynamic_cast<MenuItem*>(all[(from + i) % all.size()].get());
                    if (!next || next->disabled() || next->text().empty() || std::tolower(static_cast<unsigned char>(next->text()[0])) != letter) continue;
                    setCurrent(next, true);
                    break;
                }
            } else {
                event.handled = false;
            }
            break;
        }
        default: break;
    }
}

void Menu::update(float dt) {

    if (settled_ || !document()) return;
    restedFor_ += dt;
    if (restedFor_ < kRest) return;
    settled_ = true;
    auto* item = current();
    if (item && document()->popupOf(*item)) return;
    document()->closePopupsOf(*this);
    if (item && item->opens_ && item->is(Hover)) open(*item, false);
}

// ---- MenuBar ---------------------------------------------------------------------------------

namespace {

    class MenuTitle: public Element {

    public:
        MenuTitle(const std::string& title, std::function<void(Menu&)> fill): Element("menutitle"), fill_(std::move(fill)) { text_ = title; }

        void handle(InputEvent& event) override {
            Document* ui = document();
            if (!ui || event.target != this) return;
            if (event.type == InputEvent::Type::PointerDown && event.button == 0) {
                open();
            } else if (event.type == InputEvent::Type::PointerEnter && parent()) {
                // Along the bar, from one open menu to the next.
                for (const auto& c : parent()->children()) {
                    if (c.get() != this && ui->popupOf(*c)) {
                        open();
                        return;
                    }
                }
            }
        }

        void update(float) override { setClass("ui-open", document() && document()->popupOf(*this)); }

    private:
        std::function<void(Menu&)> fill_;

        void open() {
            auto menu = std::make_shared<Menu>();
            if (fill_) fill_(*menu);
            document()->closePopup();
            if (!menu->children().empty()) document()->openPopup(std::move(menu), *this);
        }
    };

}// namespace

MenuBar::MenuBar(): Element("menubar") {}

Element& MenuBar::menu(const std::string& title, std::function<void(Menu&)> fill) {
    // After the last menu, and before whatever else stands in the bar.
    size_t at = 0;
    for (size_t i = 0; i < children().size(); ++i) {
        if (dynamic_cast<MenuTitle*>(children()[i].get())) at = i + 1;
    }
    auto made = std::make_shared<MenuTitle>(title, std::move(fill));
    Element& out = *made;
    insert(at, std::move(made));
    return out;
}

// ---- Dialog -----------------------------------------------------------------------------------

Dialog::Dialog(std::string title): Panel(std::move(title)) {
    addClass("ui-dialog");
    setMovable();
}

Element& Dialog::foot() {
    if (!foot_) foot_ = &add<Element>().addClass("ui-foot");
    return *foot_;
}

void Dialog::setPrimary(Element& button) {
    button.addClass("primary");
    primary_ = button.weak_from_this();
}

Button& Dialog::action(const std::string& text, std::function<void()> onClick, bool primary) {

    auto& button = foot().add<Button>(text, [this, onClick = std::move(onClick)] {
        const auto keep = shared_from_this();
        close();
        if (onClick) onClick();
    });
    if (primary) setPrimary(button);
    return button;
}

Dialog& Dialog::onCancel(std::function<void()> handler) {
    cancel_ = std::move(handler);
    return *this;
}

void Dialog::close() {
    if (document()) document()->closeDialog(*this);
}

void Dialog::update(float dt) {

    Panel::update(dt);
    if (!document() || seenIn_.lock().get() == parent()) return;
    seenIn_ = parent()->weak_from_this();
    // The keyboard goes to what there is to type in, else to the answer that is
    // the likely one.
    Element *types = nullptr, *any = nullptr;
    const std::function<void(Element&)> look = [&](Element& e) {
        if (!e.visible()) return;
        if (e.focusable() && !e.disabled()) {
            if (!any) any = &e;
            if (!types && e.takesText()) types = &e;
        }
        for (const auto& c : e.children()) look(*c);
    };
    look(*this);
    if (document()->focused()) return;
    if (const auto primary = primary_.lock(); !types && primary) any = primary.get();
    if (Element* first = types ? types : any) document()->focus(first);
}

bool Dialog::answer(Key key) {

    const auto keep = shared_from_this();
    if (key == Key::ESCAPE) {
        close();
        if (cancel_) cancel_();
        return true;
    }
    if (key == Key::ENTER) {
        const auto primary = primary_.lock();
        if (!primary || primary->disabled()) return false;
        InputEvent click{InputEvent::Type::Click};
        primary->send(click);
        return true;
    }
    return false;
}
