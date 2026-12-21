// The parts of an interface an editor is made of: menus, dialogs, numbers to drag,
// trees and lists, text of many lines, and what an undo step is made of.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/input/PeripheralsEventSource.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/ui/ui.hpp"

#include <any>
#include <clocale>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace threepp;
using Catch::Approx;

namespace {

    void settle(ui::Document& doc, int frames = 4, float dt = 0.f) {
        for (int i = 0; i < frames; ++i) doc.update(dt);
    }

    void click(ui::Document& doc, const Vector2& at, int button = 0, int mods = 0) {
        doc.pointerMove(at);
        doc.pointerDown(button, mods);
        doc.pointerUp(button, mods);
        settle(doc);
        doc.update(0.25f);// the next one is no double click
        doc.update(0.25f);
    }

    void click(ui::Document& doc, const ui::Element& element, int button = 0) { click(doc, element.bounds().center(), button); }

    void press(ui::Document& doc, Key key, int mods = 0) {
        doc.key(key, true, mods);
        doc.key(key, false, mods);
        settle(doc);
    }

    void type(ui::Document& doc, const std::string& text) {
        for (const char c : text) doc.text(static_cast<char32_t>(c));
        settle(doc);
    }

    ui::Menu* menu(ui::Document& doc) { return dynamic_cast<ui::Menu*>(doc.popup()); }

    ui::Element& item(ui::Document& doc, const std::string& text) {
        REQUIRE(doc.popup());
        ui::Element* found = nullptr;
        for (const auto& c : doc.popup()->children()) {
            if (c->text() == text) found = c.get();
        }
        REQUIRE(found);
        return *found;
    }

    size_t menus(const ui::Document& doc) {
        size_t n = 0;
        for (const auto& c : doc.root().children()) n += dynamic_cast<const ui::Menu*>(c.get()) != nullptr;
        return n;
    }

}// namespace

// ---- Menus --------------------------------------------------------------------------------

TEST_CASE("a menu bar opens, passes from menu to menu, and is gone after a choice") {

    ui::Document doc(800, 600);
    auto& bar = doc.add<ui::MenuBar>();
    std::string chosen;
    bool grid = false;
    int filled = 0;
    auto& file = bar.menu("File", [&](ui::Menu& m) {
        ++filled;
        m.item("Open", [&] { chosen = "open"; }, "Ctrl+O");
        m.separator();
        m.item("Save", [&] { chosen = "save"; }).setDisabled(true);
        m.check("Grid", grid);
    });
    auto& edit = bar.menu("Edit", [&](ui::Menu& m) { m.item("Undo", [&] { chosen = "undo"; }); });
    bar.add<ui::Label>("at the end");
    bar.menu("Help", [](ui::Menu& m) { m.item("About", {}); });
    CHECK(bar.children().back()->type() == "label");
    settle(doc);
    CHECK_FALSE(doc.wantsKeyboard());

    click(doc, file);
    REQUIRE(menu(doc));
    CHECK(filled == 1);
    CHECK(doc.wantsKeyboard());
    CHECK(menu(doc)->bounds().x == Approx(file.bounds().x));
    CHECK(menu(doc)->bounds().y == Approx(file.bounds().bottom() + 4));

    doc.pointerMove(edit.bounds().center());
    settle(doc);
    CHECK(doc.popupOf(edit));
    CHECK_FALSE(doc.popupOf(file));
    click(doc, item(doc, "Undo"));
    CHECK(chosen == "undo");
    CHECK_FALSE(doc.popup());

    // Closed, passing over it opens nothing.
    doc.pointerMove(file.bounds().center());
    settle(doc);
    CHECK_FALSE(doc.popup());

    // What cannot be chosen is not, and leaves the menu open.
    click(doc, file);
    click(doc, item(doc, "Save"));
    CHECK(chosen == "undo");
    CHECK(doc.popup());
    click(doc, item(doc, "Grid"));
    CHECK(grid);
    CHECK_FALSE(doc.popup());

    // A second press on the title closes it, and one anywhere else.
    click(doc, file);
    click(doc, file);
    CHECK_FALSE(doc.popup());
    click(doc, file);
    click(doc, {600, 400});
    CHECK_FALSE(doc.popup());
}

TEST_CASE("what lies over everything can be drawn apart, over another interface") {

    ui::Document doc(400, 300);
    auto& bar = doc.add<ui::MenuBar>();
    auto& file = bar.menu("File", [](ui::Menu& m) { m.item("Open", {}); });
    auto& button = doc.add<ui::Button>("Press", [] {});
    button.setTooltip("What it does");
    settle(doc);
    const size_t alone = doc.update(0.f).primitives.size();
    CHECK(doc.popups().primitives.empty());

    const auto drawn = [&] { return std::pair{doc.update(0.f).primitives.size(), doc.popups().primitives.size()}; };
    doc.setPopupsApart(true);
    CHECK(drawn() == std::pair<size_t, size_t>{alone, 0});

    click(doc, file);
    doc.pointerLeave();
    settle(doc, 3, 0.25f);
    const auto [under, over] = drawn();
    CHECK(over > 0);
    CHECK(doc.popups().width == 400.f);
    CHECK(doc.popups().atlas == doc.update(0.f).atlas);
    doc.setPopupsApart(false);
    settle(doc);
    CHECK(doc.update(0.f).primitives.size() == under + over);
    CHECK(doc.popups().primitives.empty());
    doc.setPopupsApart(true);
    doc.closePopup();
    settle(doc, 3, 0.25f);
    CHECK(drawn().second == 0);

    doc.pointerMove(button.bounds().center());
    settle(doc, 8, 0.25f);
    CHECK(drawn().second > 0);// the tooltip
    doc.openDialog("Sure?");
    settle(doc, 8, 0.25f);
    CHECK(doc.popups().primitives.front().rect[2] == 400.f);// what is behind it is dimmed, all of it
}

TEST_CASE("an item of a menu can have a tooltip, and nothing under the menu has") {

    ui::Document doc(400, 300);
    auto& button = doc.add<ui::Button>("Press", [] {});
    button.setTooltip("What it does");
    doc.openMenu([](ui::Menu& m) {
        m.item("Reference", {}).setTooltip("Only the path is written");
        m.item("Missing", {}).setDisabled(true).setTooltip("Not in this build");
    }, {150, 100});
    settle(doc);
    const auto tooltip = [&]() -> std::string {
        for (const auto& c : doc.root().children()) {
            if (c->type() == "tooltip") return c->text();
        }
        return "";
    };
    const auto rest = [&](const ui::Element& e) {
        doc.pointerMove(e.bounds().center());
        settle(doc, 8, 0.25f);
    };
    rest(item(doc, "Reference"));
    CHECK(tooltip() == "Only the path is written");
    rest(item(doc, "Missing"));
    CHECK(tooltip() == "Not in this build");
    rest(button);
    CHECK(tooltip().empty());
    doc.closePopup();
    doc.pointerMove(button.bounds().center() + Vector2(1, 0));
    settle(doc, 8, 0.25f);
    CHECK(tooltip() == "What it does");
}

TEST_CASE("menus in menus, with the pointer and with the keys") {

    ui::Document doc(600, 300);
    std::string chosen;
    const auto fill = [&](ui::Menu& m) {
        m.item("One", [&] { chosen = "one"; });
        m.submenu("More", [&](ui::Menu& more) {
            more.item("Two", [&] { chosen = "two"; });
            more.submenu("Even more", [&](ui::Menu& even) { even.item("Three", [&] { chosen = "three"; }); });
        });
        m.item("Last", [&] { chosen = "last"; });
    };
    doc.openMenu(fill, {50, 50});
    settle(doc);
    REQUIRE(menus(doc) == 1);
    CHECK(menu(doc)->bounds().x == Approx(50));
    auto& first = *menu(doc);
    auto& more = item(doc, "More");
    doc.pointerMove(more.bounds().center());
    doc.update(0.05f);
    CHECK(menus(doc) == 1);// only passing by
    doc.update(0.2f);
    settle(doc);
    REQUIRE(menus(doc) == 2);
    CHECK(menu(doc)->bounds().x >= first.bounds().right() - 5);

    // On the way there, across the one below, it stays.
    doc.pointerMove(first.children()[2]->bounds().center());
    doc.update(0.05f);
    CHECK(menus(doc) == 2);
    doc.pointerMove(item(doc, "Even more").bounds().center());
    doc.update(0.2f);
    settle(doc);
    REQUIRE(menus(doc) == 3);
    click(doc, item(doc, "Three"));
    CHECK(chosen == "three");
    CHECK(menus(doc) == 0);

    // With the keys.
    doc.openMenu(fill, {50, 50});
    settle(doc);
    press(doc, Key::DOWN);
    press(doc, Key::DOWN);
    press(doc, Key::RIGHT);
    CHECK(menus(doc) == 2);
    press(doc, Key::LEFT);
    CHECK(menus(doc) == 1);
    press(doc, Key::RIGHT);
    press(doc, Key::ESCAPE);
    CHECK(menus(doc) == 1);
    press(doc, Key::L);
    press(doc, Key::ENTER);
    CHECK(chosen == "last");
    CHECK(menus(doc) == 0);

    // In the corner it keeps clear of the edges, on the first frame too.
    doc.openMenu(fill, {595, 295});
    doc.update(0.f);
    CHECK(menu(doc)->bounds().right() <= 600.5f);
    CHECK(menu(doc)->bounds().bottom() <= 300.5f);
}

TEST_CASE("the right button opens the menu of the innermost element that has one") {

    ui::Document doc(400, 300);
    auto& outer = doc.add<ui::Element>();
    outer.setStyle("width: 200px; height: 200px; background: black; padding: 50px");
    auto& inner = outer.add<ui::Element>();
    inner.setStyle("height: 40px; background: white");
    outer.setContextMenu([](ui::Menu& m) { m.item("Outer", {}); });
    inner.setContextMenu([](ui::Menu& m) { m.item("Inner", {}); });
    settle(doc);
    click(doc, inner, 1);
    CHECK(item(doc, "Inner").text() == "Inner");
    press(doc, Key::ESCAPE);
    click(doc, {20, 20}, 1);
    CHECK(item(doc, "Outer").text() == "Outer");
    press(doc, Key::ESCAPE);
    outer.setContextMenu([](ui::Menu& m) { m.item("Another", {}); });
    click(doc, {20, 20}, 1);
    CHECK(menu(doc)->children().size() == 1);
    CHECK(item(doc, "Another").text() == "Another");
}

// ---- Dialogs -------------------------------------------------------------------------------

TEST_CASE("beside an open menu the wheel does nothing, and the right button opens another") {

    ui::Document doc(400, 300);
    std::string about;
    auto& a = doc.add<ui::Element>();
    a.setStyle("height: 60px; background: black");
    a.setContextMenu([&](ui::Menu& m) { about = "a"; m.item("Of a", {}); });
    auto& b = doc.add<ui::Element>();
    b.setStyle("height: 60px; background: white");
    b.setContextMenu([&](ui::Menu& m) { about = "b"; m.item("Of b", {}); });
    settle(doc);

    click(doc, {20, 30}, 1);
    REQUIRE(menu(doc));
    CHECK(about == "a");
    doc.pointerMove({300, 250});// the scene
    CHECK(doc.wheel({0, 1}));
    CHECK(menu(doc));
    click(doc, {300, 90}, 1);
    CHECK(about == "b");
    CHECK(menus(doc) == 1);
    CHECK(menu(doc)->bounds().x == Approx(300));
    doc.pointerMove({300, 250});
    CHECK(doc.pointerDown(1));// in the scene it only closes
    CHECK(doc.pointerUp(1));
    CHECK_FALSE(menu(doc));
    CHECK_FALSE(doc.wheel({0, 1}));
}

TEST_CASE("a dialog keeps the rest from being used until it is answered") {

    ui::Document doc(800, 600);
    int behind = 0;
    auto& button = doc.add<ui::Button>("Behind", [&] { ++behind; });
    button.setStyle("position: absolute; left: 10px; top: 10px");
    auto& field = doc.add<ui::TextField>("text");
    field.setStyle("position: absolute; left: 10px; top: 60px; width: 100px");
    settle(doc);
    click(doc, field);
    REQUIRE(doc.focused() == &field);

    std::string answer;
    auto& d = doc.openDialog("Unsaved changes");
    d.label("Save them?");
    d.action("Save", [&] { answer = "save"; }, true);
    auto& discard = d.action("Discard", [&] { answer = "discard"; });
    d.onCancel([&] { answer = "cancel"; });
    settle(doc);
    CHECK(doc.dialog() == &d);
    CHECK(doc.wantsKeyboard());
    CHECK(d.bounds().center().x == Approx(400).margin(1));
    CHECK(d.bounds().center().y == Approx(300).margin(1));

    click(doc, button);
    CHECK(behind == 0);
    for (int i = 0; i < 5; ++i) {
        press(doc, Key::TAB);
        REQUIRE(doc.focused());
        const ui::Element* e = doc.focused();
        while (e && e != &d) e = e->parent();
        CHECK(e == &d);
    }
    click(doc, discard);
    CHECK(answer == "discard");
    CHECK_FALSE(doc.dialog());
    CHECK(doc.focused() == &field);
    click(doc, button);
    CHECK(behind == 1);

    auto& again = doc.openDialog("Again");
    again.action("Yes", [&] { answer = "yes"; }, true);
    again.onCancel([&] { answer = "escaped"; });
    settle(doc);
    press(doc, Key::ENTER);
    CHECK(answer == "yes");
    auto& third = doc.openDialog("Third");
    third.onCancel([&] { answer = "escaped"; });
    settle(doc);
    press(doc, Key::ESCAPE);
    CHECK(answer == "escaped");
    CHECK_FALSE(doc.dialog());
}

TEST_CASE("a dialog with a field and a menu in it, and one on top of another") {

    ui::Document doc(800, 600);
    std::string name = "scene";
    int kind = 0;
    std::string saved;
    auto& d = doc.openDialog("Save as");
    auto& field = d.textField("Name", name);
    auto& select = d.select("Kind", kind, {"json", "tpz"});
    d.action("Save", [&] { saved = name; }, true);
    settle(doc);
    CHECK(doc.focused() == &field);

    click(doc, select);
    REQUIRE(doc.popup());
    click(doc, *doc.popup()->children()[1]);
    CHECK(kind == 1);
    CHECK(doc.dialog() == &d);

    // Escape closes the menu first, and then the dialog.
    click(doc, select);
    press(doc, Key::ESCAPE);
    CHECK_FALSE(doc.popup());
    CHECK(doc.dialog() == &d);

    auto& sure = doc.openDialog("Replace it?");
    sure.action("Replace", {}, true);
    settle(doc);
    CHECK(doc.dialog() == &sure);
    press(doc, Key::ENTER);
    CHECK(doc.dialog() == &d);
    CHECK(saved.empty());

    click(doc, field);
    field.selectAll();
    type(doc, "other");
    press(doc, Key::ENTER);
    CHECK(saved == "other");
    CHECK_FALSE(doc.dialog());
}

// ---- Edits ----------------------------------------------------------------------------------

namespace {

    using Said = std::vector<std::string>;

    // What a command stack would be told.
    struct Log {
        Said said;
        Log(ui::Element& element, const std::function<std::string()>& state) {
            element.on(ui::InputEvent::Type::EditBegin, [this, state](ui::InputEvent&) { said.push_back("begin " + state()); });
            element.on(ui::InputEvent::Type::EditEnd, [this, state](ui::InputEvent&) { said.push_back("end " + state()); });
        }
        Said take() { return std::exchange(said, {}); }
    };

}// namespace

TEST_CASE("every way to change something is one edit, with the value before and after") {

    ui::Document doc(400, 500);
    auto& panel = doc.add<ui::Panel>("Inspector");
    float v = 0.f;
    bool on = false;
    int choice = 0;
    Color color(0xff0000);
    std::string text = "ab";
    auto& slider = panel.slider("Slider", v, 0.f, 100.f, 1.f);
    auto& checkbox = panel.checkbox("On", on);
    auto& select = panel.select("Choice", choice, {"a", "b"});
    auto& paint = panel.color("Paint", color);
    auto& field = panel.textField("Text", text);
    settle(doc);

    Log log(panel, [&] { return ui::format(v, 0) + " " + std::to_string(on) + std::to_string(choice) + " " + text; });

    // A drag, however many steps it has.
    const auto box = slider.bounds();
    doc.pointerMove({box.x + 7, box.center().y});
    doc.pointerDown();
    CHECK(log.take().empty());// nothing has changed yet
    for (int i = 1; i <= 10; ++i) doc.pointerMove({box.x + 7 + (box.w - 14) * 0.05f * static_cast<float>(i), box.center().y});
    doc.pointerUp();
    CHECK(log.take() == Said{"begin 0 00 ab", "end 50 00 ab"});

    // A key held down.
    slider.focus();
    doc.key(Key::RIGHT, true);
    doc.key(Key::RIGHT, true);
    doc.key(Key::RIGHT, false);
    CHECK(log.take() == Said{"begin 50 00 ab", "end 52 00 ab"});

    click(doc, *checkbox.children()[0]);
    CHECK(log.take() == Said{"begin 52 00 ab", "end 52 10 ab"});

    click(doc, select);
    click(doc, *doc.popup()->children()[1]);
    CHECK(log.take() == Said{"begin 52 10 ab", "end 52 11 ab"});

    click(doc, paint);
    const auto picker = doc.popup()->children()[0]->bounds();
    doc.pointerMove({picker.x + 20, picker.y + 20});
    doc.pointerDown();
    doc.pointerMove({picker.x + 60, picker.y + 50});
    doc.pointerMove({picker.x + 70, picker.y + 50});
    doc.pointerUp();
    CHECK(log.take().size() == 2);
    CHECK(color.getHex() != 0xff0000);
    press(doc, Key::ESCAPE);

    // Typing, until the field is left.
    click(doc, field);
    press(doc, Key::END);
    type(doc, "cde");
    CHECK(log.take() == Said{"begin 52 11 ab"});
    click(doc, *checkbox.children()[0]);
    CHECK(log.take() == Said{"end 52 11 abcde", "begin 52 11 abcde", "end 52 01 abcde"});

    // And what goes away while it is being typed in ends its edit.
    click(doc, field);
    type(doc, "x");
    panel.body().clear();
    CHECK(log.take().size() == 2);
}

TEST_CASE("a number is dragged, typed, stepped and taken back") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float v = 1.f;
    auto& field = panel.number("Value", v, 0.1);
    field.setRange(-5, 5);
    settle(doc);
    Log log(panel, [&] { return ui::format(v, 2); });

    const auto at = field.bounds().center();
    doc.pointerMove(at);
    doc.pointerDown();
    for (int i = 1; i <= 24; ++i) doc.pointerMove({at.x + static_cast<float>(i), at.y});
    CHECK_FALSE(doc.wantsKeyboard());// it is not being typed in
    doc.pointerUp();
    settle(doc);
    CHECK(v == Approx(2.0f).margin(0.11));// 0.05 a unit, after the first few
    const auto said = log.take();
    REQUIRE(said.size() == 2);
    CHECK(said[0] == "begin 1.00");

    // Far beyond its range and back: it follows as soon as it turns.
    doc.pointerMove(at);
    doc.pointerDown();
    doc.pointerMove({at.x + 5, at.y});
    doc.pointerMove({at.x + 500, at.y});
    CHECK(v == 5.f);
    doc.pointerMove({at.x + 480, at.y});
    CHECK(v == Approx(4.f));
    doc.pointerUp();
    settle(doc);
    log.take();

    // A click selects it, to type another.
    click(doc, at);
    CHECK(doc.focused() == &field);
    type(doc, "3.25");
    CHECK(v == 3.25f);
    press(doc, Key::ENTER);
    CHECK(log.take() == Said{"begin 4.00", "end 3.25"});
    // Enter is the end of it: the keys are the scene's again.
    CHECK(doc.focused() == nullptr);
    CHECK_FALSE(doc.wantsKeyboard());

    // Escape takes back what was typed since.
    click(doc, at);
    type(doc, "7");
    press(doc, Key::ESCAPE);
    CHECK(v == 3.25f);// and not what there was room to show of it
    CHECK(doc.focused() != &field);

    // In a field that is being typed in, a drag selects.
    click(doc, at);
    const float before = v;
    doc.pointerMove({field.contentBox().x + 1, at.y});
    doc.pointerDown();
    doc.pointerMove({field.contentBox().right(), at.y});
    doc.pointerUp();
    CHECK(v == before);
    CHECK_FALSE(field.selectedText().empty());
}

TEST_CASE("three numbers are one vector") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    Vector3 p(1, 2, 3);
    auto& field = panel.vector("Position", p);
    settle(doc);
    int heard = 0;
    field.onChange([&](const Vector3& now) {
        ++heard;
        CHECK(now == p);
    });
    click(doc, field.field(1));
    type(doc, "8");
    CHECK(p == Vector3(1, 8, 3));
    CHECK(heard == 1);
    p.z = 5;
    settle(doc);
    press(doc, Key::ENTER);
    CHECK(field.field(2).value() == 5);
    CHECK(field.field(2).bounds().right() <= panel.bounds().right());
    CHECK(field.field(2).contentBox().w > 36);// for -2.00
}

TEST_CASE("the number beside a slider is one edit with it, and goes by its range") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float v = 0.f;
    auto& slider = panel.slider("Speed", v, 0.f, 10.f);
    auto& number = *slider.parent()->children()[1];
    slider.setRange(0.f, 100.f, 1.f);
    v = 50.f;
    settle(doc);
    CHECK(number.text() == "50");

    Log log(panel, [&] { return ui::format(v, 0); });
    click(doc, number);
    type(doc, "42");
    press(doc, Key::ENTER);
    CHECK(log.take() == Said{"begin 50", "end 42"});

    doc.focus(nullptr);
    const auto at = number.bounds().center();
    doc.pointerMove(at);
    doc.pointerDown();
    for (int i = 1; i <= 24; ++i) doc.pointerMove({at.x + static_cast<float>(i), at.y});
    doc.pointerUp();
    CHECK(v > 45.f);
    CHECK(log.take() == Said{"begin 42", "end " + ui::format(v, 0)});
}

TEST_CASE("a variable beyond the range of its slider is shown as it is") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float v = 4.2f;
    auto& slider = panel.slider("Speed", v, 0.f, 1.f);
    auto& number = dynamic_cast<ui::NumberField&>(*slider.parent()->children()[1]);
    const auto thumb = [&] { return (slider.children()[1]->bounds().x - slider.bounds().x) / (slider.bounds().w - slider.children()[1]->bounds().w); };
    settle(doc);
    CHECK(slider.value() == 4.2f);
    CHECK(number.text() == "4.20");
    CHECK(thumb() == Approx(1.f).margin(0.01));
    slider.setRange(0.f, 2.f);
    CHECK(slider.value() == 4.2f);
    slider.setRange(0.f, 1.f);
    v = -3.f;
    settle(doc);
    doc.update(1.f);// the thumb takes its time
    CHECK(number.text() == "-3.00");
    CHECK(thumb() == Approx(0.f).margin(0.01));

    // To look at it, or to write what it says, changes nothing.
    v = 4.2f;
    settle(doc);
    Log log(panel, [&] { return ui::format(v, 2); });
    click(doc, number);
    press(doc, Key::ENTER);
    doc.focus(nullptr);
    settle(doc);
    CHECK(v == 4.2f);
    CHECK(log.take().empty());
    click(doc, number);
    type(doc, "4.2");
    CHECK_FALSE(number.hasClass("ui-invalid"));
    doc.focus(nullptr);
    settle(doc);
    CHECK(v == 4.2f);
    log.take();

    // Escape brings it back, from beyond the range as well.
    click(doc, number);
    type(doc, "0.5");
    CHECK(v == 0.5f);
    press(doc, Key::ESCAPE);
    CHECK(v == 4.2f);
    CHECK(log.take() == Said{"begin 4.20", "end 4.20"});

    // What is chosen is in the range. A step does not go further out.
    slider.focus();
    press(doc, Key::RIGHT);
    CHECK(v == 4.2f);
    press(doc, Key::LEFT);
    CHECK(v == 1.f);
    v = 4.2f;
    settle(doc);
    doc.pointerMove({slider.bounds().x + slider.bounds().w - 1, slider.bounds().center().y});
    doc.pointerDown();
    doc.pointerUp();
    CHECK(v == 1.f);
    v = 4.2f;
    settle(doc);
    click(doc, number);
    type(doc, "9");
    press(doc, Key::ENTER);
    CHECK(v == 1.f);

    // There is no variable to be wrong about here.
    CHECK(ui::Slider(0.f, 1.f, 4.2f).value() == 1.f);
}

TEST_CASE("a variable beyond the range of its number is shown as it is") {

    ui::Document doc(400, 300);
    double v = 7.0;
    auto& field = doc.add<ui::NumberField>(0.0, 0.1);
    field.bind(v);
    field.setRange(0, 5);
    settle(doc);
    CHECK(field.text() == "7.0");
    field.focus();
    press(doc, Key::UP);
    CHECK(v == 7.0);
    press(doc, Key::DOWN);
    CHECK(v == 5.0);

    v = 7.0;
    doc.focus(nullptr);
    settle(doc);
    const auto at = field.bounds().center();
    doc.pointerMove(at);
    doc.pointerDown();
    for (int i = 1; i <= 20; ++i) doc.pointerMove({at.x + static_cast<float>(i), at.y});
    CHECK(v == 7.0);
    doc.pointerMove({at.x + 18, at.y});
    CHECK(v == 5.0);
    doc.pointerUp();
}

TEST_CASE("an edit ends also where no key and no button is let go of") {

    ui::Document doc(400, 400);
    auto& panel = doc.add<ui::Panel>();
    float v = 0.f;
    Color color(0xff0000);
    auto& slider = panel.slider("Slider", v, 0.f, 10.f);
    auto& paint = panel.color("Paint", color);
    auto& area = panel.body().add<ui::TextArea>("two");
    area.setStyle("height: 60px");
    settle(doc);
    Log log(panel, [&] { return ui::format(v, 0) + " " + area.text(); });

    slider.choose(5.f);
    CHECK(log.take() == Said{"begin 0 two", "end 5 two"});
    area.insert("one ");
    CHECK(log.take() == Said{"begin 5 two", "end 5 one two"});
    area.undo();
    CHECK(log.take() == Said{"begin 5 one two", "end 5 two"});

    // Escape closes the picker under a drag.
    click(doc, paint);
    const auto picker = doc.popup()->children()[0]->bounds();
    doc.pointerMove({picker.x + 150, picker.y + 30});
    doc.pointerDown();
    press(doc, Key::ESCAPE);
    doc.pointerUp();
    settle(doc);
    CHECK(log.take().size() == 2);
}

TEST_CASE("a number typed beyond its range becomes the end of it") {

    ui::Document doc(400, 300);
    double v = 0.1;
    auto& field = doc.add<ui::NumberField>(0.0, 0.1);
    field.setRange(100, 0);// either way round
    field.bind(v);
    settle(doc);
    CHECK(field.value() == 0.1);
    click(doc, field);
    type(doc, "250");
    CHECK(field.hasClass("ui-invalid"));
    press(doc, Key::ENTER);
    CHECK(v == 100.0);
    CHECK(field.text() == "100.0");
    CHECK_FALSE(field.hasClass("ui-invalid"));

    int n = 5;
    auto& whole = doc.add<ui::NumberField>(0.0, 1.0);
    whole.bind(n);
    settle(doc);
    click(doc, whole);
    type(doc, "3000000000");
    CHECK(n == std::numeric_limits<int>::max());
    CHECK(ui::format(1.0e70, 0).size() == 71);
    CHECK(ui::NumberField(3.0e-7, 1.0e-7).text() == "0.0000003");
    CHECK(ui::NumberField(0.5, 1.0 / 3.0).text() == "0.500000");
}

TEST_CASE("a number field shows its variable when it is not being typed in, and Escape gives back the very value") {

    ui::Document doc(400, 300);
    double v = 1.0;
    auto& field = doc.add<ui::NumberField>(0.0, 0.1);
    field.bind(v);
    settle(doc);
    click(doc, field);
    type(doc, "2");
    v = 3.0;
    settle(doc);
    CHECK(field.text() == "2");
    press(doc, Key::ENTER);
    v = 0.1;
    settle(doc);
    CHECK(field.text() == "0.1");
    click(doc, field);// Enter gave the keys back
    field.selectAll();
    type(doc, "7");
    CHECK(v == 7.0);
    press(doc, Key::ESCAPE);
    CHECK(v == 0.1);

    click(doc, field);
    v = 9.0;
    press(doc, Key::UP);// from what it is now
    CHECK(v == Approx(9.1));

    field.setReadOnly(true);
    press(doc, Key::UP);
    doc.focus(nullptr);
    const auto at = field.bounds().center();
    doc.pointerMove(at);
    doc.pointerDown();
    doc.pointerMove({at.x + 5, at.y});
    doc.pointerMove({at.x + 50, at.y});
    doc.pointerUp();
    CHECK(v == Approx(9.1));
}

TEST_CASE("a slider stops at its last whole step, and its keys go the way it lies") {

    ui::Document doc(400, 300);
    auto& odd = doc.add<ui::Slider>(1.f, 10.f, 9.f, 2.f);
    auto& tenths = doc.add<ui::Slider>(0.f, 1.f, 0.f, 0.1f);
    auto& reversed = doc.add<ui::Slider>(10.f, 0.f, 5.f, 1.f);
    settle(doc);
    odd.focus();
    press(doc, Key::RIGHT);
    CHECK(odd.value() == 9.f);
    press(doc, Key::END);
    CHECK(odd.value() == 9.f);
    tenths.focus();
    press(doc, Key::END);
    CHECK(tenths.value() == 1.f);

    const auto thumb = [&] { return reversed.children()[1]->bounds().x; };
    const float before = thumb();
    reversed.focus();
    press(doc, Key::RIGHT);
    doc.update(1.f);
    CHECK(reversed.value() == 4.f);
    CHECK(thumb() > before);
}

TEST_CASE("a logarithmic slider gives each tenfold the same length") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float density = 0.01f, fromZero = 0.5f;
    auto& tenfolds = panel.slider("Density", density, 0.001f, 1.f).setLogarithmic();
    auto& zero = panel.slider("Haze", fromZero, 0.f, 1.f).setLogarithmic();
    settle(doc);
    doc.update(1.f);// the thumb takes its time
    const auto share = [](ui::Slider& s) {
        const auto box = s.bounds(), thumb = s.children()[1]->bounds();
        return (thumb.x - box.x) / (box.w - thumb.w);
    };
    CHECK(share(tenfolds) == Approx(1.f / 3.f).margin(0.01));

    click(doc, tenfolds);
    CHECK(density == Approx(std::sqrt(0.001f)).margin(0.0005));

    // From 0 the scale begins at a thousandth of the range, and the left end is 0 itself.
    click(doc, Vector2{zero.bounds().x + 1.f, zero.bounds().center().y});
    CHECK(fromZero == 0.f);
    zero.focus();
    press(doc, Key::RIGHT);
    CHECK(fromZero > 0.f);
    CHECK(fromZero < 0.01f);
}

TEST_CASE("a slider for an int, or through a binding, writes whole steps") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    int count = 3;
    unsigned segments = 4;
    auto& whole = panel.slider("Count", count, 0, 10);
    auto& bound = panel.slider("Segments", {[&] { return static_cast<float>(segments); },
                                            [&](float v) { segments = static_cast<unsigned>(v); }},
                               1.f, 64.f, 1.f);
    settle(doc);
    auto& number = *whole.parent()->children()[1];
    CHECK(number.text() == "3");

    click(doc, whole);
    CHECK(count == 5);
    whole.focus();
    press(doc, Key::RIGHT);
    CHECK(count == 6);
    count = 9;
    settle(doc);
    CHECK(whole.value() == 9.f);

    click(doc, bound);
    CHECK((segments == 32 || segments == 33));
    segments = 7;
    settle(doc);
    CHECK(bound.value() == 7.f);
}

TEST_CASE("numbers are written and read with a point, whatever the locale") {

    const std::string before = std::setlocale(LC_NUMERIC, nullptr);
    const bool comma = std::setlocale(LC_NUMERIC, "nb_NO.UTF-8") || std::setlocale(LC_NUMERIC, "de_DE.UTF-8");
    ui::Document doc(400, 300);
    float v = 2.5f;
    auto& panel = doc.add<ui::Panel>();
    auto& slider = panel.slider("Speed", v, 0.f, 10.f);
    settle(doc);
    const auto box = slider.bounds(), thumb = slider.children()[1]->bounds();
    auto& number = *slider.parent()->children()[1];
    const std::string shown = number.text();
    click(doc, number);
    type(doc, "3.5");
    std::setlocale(LC_NUMERIC, before.c_str());
    if (!comma) return;// there is no such locale here
    CHECK(shown == "2.50");
    CHECK(thumb.x - box.x == Approx(0.25f * (box.w - thumb.w)).margin(0.6));
    CHECK(v == 3.5f);
}

TEST_CASE("a panel, tabs, a list and a dock are cleared and filled again") {

    ui::Document doc(600, 500);
    auto& dock = doc.add<ui::Dock>();
    auto& panel = dock.addPanel("Inspector");
    float v = 1.f;
    panel.slider("A", v, 0, 10);
    auto& section = panel.section("More");
    section.label("x");
    settle(doc);
    section.clear();
    section.label("y");
    CHECK(section.body().children().size() == 1);
    CHECK(section.children().size() == 2);// the heading stays
    panel.clear();
    CHECK(panel.body().children().empty());
    auto& slider = panel.slider("B", v, 0, 10);
    settle(doc);
    CHECK(panel.title().text() == "Inspector");
    CHECK(slider.bounds().y > panel.title().bounds().y);

    auto& tabs = panel.body().add<ui::Tabs>();
    tabs.addPage("a");
    tabs.addPage("b");
    tabs.clear();
    CHECK(tabs.count() == 0);
    CHECK(tabs.selected() == -1);
    tabs.addPage("c").label("in c");
    CHECK(tabs.selected() == 0);

    auto& list = panel.body().add<ui::List>(50, [](size_t i, ui::Element& row) { row.add<ui::Label>(std::to_string(i)); });
    list.setStyle("height: 60px");
    auto& area = panel.body().add<ui::TextArea>("text");
    settle(doc);
    list.clear();
    area.clear();
    settle(doc);
    CHECK(list.count() == 0);
    CHECK_FALSE(list.row(0));
    CHECK(area.text().empty());
    list.setCount(2);
    settle(doc);
    CHECK(list.row(1));

    // What a control is made of is not the user's to take away.
    auto& vector = panel.body().add<ui::VectorField>(Vector3(1, 2, 3));
    auto& box = panel.body().add<ui::Checkbox>("On");
    auto& progress = panel.body().add<ui::Progress>(0.5f);
    for (ui::Element* control : std::initializer_list<ui::Element*>{&slider, &vector, &box, &progress}) {
        const size_t parts = control->children().size();
        control->clear();
        CHECK(control->children().size() == parts);
    }
    doc.openMenu([](ui::Menu& m) { m.item("Cut", {}).clear(); }, {10, 10});
    CHECK_FALSE(item(doc, "Cut").children().empty());
    doc.closePopup();

    dock.addPanel("Floats", ui::Dock::Side::None);
    dock.clear();
    settle(doc);
    CHECK(dock.panels(ui::Dock::Side::Left).empty());
    CHECK(dock.panels(ui::Dock::Side::None).empty());
    CHECK(dock.center().bounds().w == Approx(600));
    dock.addPanel("Again");
    settle(doc);
    CHECK(dock.center().bounds().w < 600);
}

TEST_CASE("a long list of a select opens where the chosen one is") {

    ui::Document doc(400, 500);
    std::vector<std::string> options;
    for (int i = 0; i < 100; ++i) options.push_back("option " + std::to_string(i));
    auto& select = doc.add<ui::Select>(options, 90);
    settle(doc);
    click(doc, select);
    const auto seen = [&](size_t i) {
        const auto list = doc.popup()->bounds(), line = doc.popup()->children()[i]->bounds();
        return line.y >= list.y - 1 && line.bottom() <= list.bottom() + 1;
    };
    REQUIRE(doc.popup());
    CHECK(seen(90));
    const auto* list = doc.popup();
    for (int i = 0; i < 9; ++i) press(doc, Key::DOWN);
    CHECK(select.index() == 99);
    CHECK(doc.popup() == list);
    CHECK(seen(99));
}

TEST_CASE("a sparkline that was filled goes on to its capacity") {

    ui::Document doc(120, 40);
    auto& line = doc.add<ui::Sparkline>(120);
    line.setStyle("width: 120px; height: 40px; color: white");
    line.setRange(0, 1);
    line.setValues({0.f, 0.f, 0.f});
    line.push(1.f);
    for (int i = 0; i < 5; ++i) line.push(0.f);
    std::vector<unsigned char> rgba(120 * 40 * 4, 0);
    doc.update(0.f).rasterize(rgba, 120, 40);
    int lit = 0;
    for (size_t i = 0; i < 120 * 12; ++i) lit += rgba[i * 4 + 3] > 60;
    CHECK(lit > 0);// the one above the rest is still there
}

// ---- Lists and trees ------------------------------------------------------------------------

TEST_CASE("of a list only the rows that are seen exist") {

    ui::Document doc(300, 200);
    std::map<size_t, int> made;
    auto& list = doc.add<ui::List>(100000, [&](size_t i, ui::Element& row) {
        ++made[i];
        row.add<ui::Label>("line " + std::to_string(i));
    });
    list.setStyle("height: 200px");
    list.setRowHeight(20);
    settle(doc);
    CHECK(made.size() < 45);
    REQUIRE(list.row(0));
    CHECK(list.row(0)->bounds().y == Approx(0));
    CHECK(list.row(3)->bounds().y == Approx(60));
    CHECK_FALSE(list.row(60));

    list.scrollToRow(50000);
    settle(doc);
    REQUIRE(list.row(50000));
    CHECK(list.row(50000)->bounds().bottom() == Approx(200).margin(0.2));
    CHECK(list.row(50000)->children()[0]->text() == "line 50000");
    CHECK_FALSE(list.row(0));
    CHECK(made.size() < 90);

    // A row that stays in sight stays the same one.
    const auto* kept = list.row(49998);
    doc.pointerMove({100, 100});
    doc.wheel({0, 1});
    settle(doc, 60, 0.02f);
    CHECK(list.row(49998) == kept);
    CHECK(made[49998] == 1);

    list.setCount(3);
    settle(doc);
    REQUIRE(list.row(2));
    CHECK(list.row(2)->bounds().y == Approx(40));
    CHECK(list.children().size() == 5);
}

TEST_CASE("a log stays at its end until the user goes up") {

    ui::Document doc(300, 100);
    auto& list = doc.add<ui::List>(0, [](size_t i, ui::Element& row) { row.add<ui::Label>(std::to_string(i)); });
    list.setStyle("height: 100px");
    list.setRowHeight(20);
    list.setFollowing(true);
    settle(doc);
    for (size_t n = 1; n <= 50; ++n) {
        list.setCount(n);
        settle(doc, 3);
    }
    REQUIRE(list.row(49));
    CHECK(list.row(49)->bounds().bottom() == Approx(100));

    doc.pointerMove({100, 50});
    doc.wheel({0, 3});
    settle(doc, 60, 0.02f);
    const float offset = list.scrollOffset();
    list.setCount(60);
    settle(doc);
    CHECK(list.scrollOffset() == Approx(offset));
    list.scrollToRow(59);
    settle(doc);
    list.setCount(70);
    settle(doc);
    CHECK(list.row(69));
}

namespace {

    using Id = ui::Tree::Id;
    using Ids = std::vector<Id>;

    // A small scene: ids are numbers, names are kept by them.
    struct Things {
        std::map<Id, Ids> in{{0, {1, 2}}, {1, {11, 12}}, {12, {121}}, {2, {}}};
        std::map<Id, std::string> names{{1, "robot"}, {2, "floor"}, {11, "base"}, {12, "arm"}, {121, "hand"}};

        void attach(ui::Tree& tree) {
            tree.setChildren([this](Id id) { return in[id]; });
            tree.setRow([this](Id id, ui::Tree::Row& row) { row.text = names[id]; });
        }
        void move(Id what, Id onto) {
            for (auto& entry : in) std::erase(entry.second, what);
            in[onto].push_back(what);
        }
    };

    std::string shown(const ui::Tree& tree) {
        std::string out;
        for (size_t i = 0; i < tree.count(); ++i) {
            const auto* row = tree.row(i);
            if (!row) continue;
            for (const auto& c : row->children()) {
                if (c->hasClass("ui-label") || c->hasClass("ui-rename")) out += (out.empty() ? "" : " ") + c->text();
            }
        }
        return out;
    }

}// namespace

TEST_CASE("a tree shows what is there, and is walked with the pointer and the keys") {

    ui::Document doc(300, 400);
    Things things;
    auto& tree = doc.add<ui::Tree>();
    things.attach(tree);
    Ids selected;
    tree.onSelect([&](Id id) { selected.push_back(id); });
    settle(doc);
    CHECK(shown(tree) == "robot floor");

    click(doc, *tree.row(0)->children()[0]);// the arrow
    CHECK(shown(tree) == "robot base arm floor");
    CHECK(selected.empty());
    click(doc, *tree.row(2));
    CHECK(selected == Ids{12});
    CHECK(tree.row(2)->hasClass("ui-selected"));
    CHECK_FALSE(doc.wantsKeyboard());

    press(doc, Key::RIGHT);
    CHECK(shown(tree) == "robot base arm hand floor");
    press(doc, Key::RIGHT);
    CHECK(tree.selected() == 121);
    press(doc, Key::LEFT);
    CHECK(tree.selected() == 12);
    press(doc, Key::LEFT);
    CHECK(shown(tree) == "robot base arm floor");
    press(doc, Key::LEFT);
    CHECK(tree.selected() == 1);
    press(doc, Key::END);
    CHECK(tree.selected() == 2);

    // It follows what it shows without being told.
    things.names[2] = "ground";
    things.in[0].push_back(3);
    things.names[3] = "lamp";
    settle(doc);
    CHECK(shown(tree) == "robot base arm ground lamp");
    things.in[1].clear();
    settle(doc);
    CHECK(shown(tree) == "robot ground lamp");

    // And is at rest when nothing changes.
    const auto version = doc.update(0.f).version;
    CHECK(doc.update(0.f).version == version);

    things.in[1] = {11, 12};
    tree.setOpen(1, false);
    CHECK(tree.reveal(121));
    settle(doc);
    CHECK(shown(tree) == "robot base arm hand ground lamp");
    CHECK_FALSE(tree.reveal(999));
}

TEST_CASE("several things in a tree are selected together") {

    ui::Document doc(300, 400);
    Things things;
    auto& tree = doc.add<ui::Tree>();
    tree.setStyle("height: 400px");
    things.attach(tree);
    tree.setOpenLevels(3);
    tree.setMultiple(true);
    std::vector<Ids> told;
    tree.onSelection([&](const Ids& ids) { told.push_back(ids); });
    std::vector<std::pair<Id, Id>> moved;
    tree.setMovable([&](Id what, Id onto) { moved.emplace_back(what, onto); });
    settle(doc);
    REQUIRE(shown(tree) == "robot base arm hand floor");// 1 11 12 121 2

    constexpr int kShift = ui::InputEvent::Shift, kControl = ui::InputEvent::Control;
    const auto at = [&](size_t i) { return tree.row(i)->bounds().center(); };

    click(doc, at(1));
    click(doc, at(4), 0, kControl);
    CHECK(tree.selection() == Ids{11, 2});
    CHECK(told == std::vector<Ids>{{11}, {11, 2}});
    CHECK(tree.row(1)->hasClass("ui-selected"));
    CHECK_FALSE(tree.row(1)->hasClass("ui-current"));
    CHECK(tree.row(4)->hasClass("ui-current"));
    click(doc, at(4), 0, kControl);
    CHECK(tree.selection() == Ids{11});

    // From the one chosen last without Shift, either way, and not further than now.
    click(doc, at(2));
    click(doc, at(4), 0, kShift);
    CHECK(tree.selection() == Ids{12, 121, 2});
    click(doc, at(0), 0, kShift);
    CHECK(tree.selection() == Ids{12, 11, 1});
    press(doc, Key::DOWN, kShift);
    CHECK(tree.selection() == Ids{12, 11});
    press(doc, Key::DOWN);
    CHECK(tree.selection() == Ids{12});

    // A click on one of several leaves that one. The right button does not: what it
    // opens is about all of them, with this one in front.
    click(doc, at(4), 0, kShift);
    click(doc, at(2), 1);
    CHECK(tree.selection() == Ids{121, 2, 12});
    click(doc, at(3));
    CHECK(tree.selection() == Ids{121});

    // Dragged by one of them they stay selected, and go into none of themselves.
    const auto drag = [&](size_t from, size_t to) {
        doc.pointerMove(at(from));
        doc.pointerDown();
        doc.pointerMove({at(from).x, at(from).y + 5.f});
        doc.pointerMove(at(to));
        doc.pointerUp();
        settle(doc);
    };
    tree.setSelection({12, 2});
    settle(doc);
    drag(4, 1);
    CHECK(moved == std::vector<std::pair<Id, Id>>{{2, 11}});
    CHECK(tree.selection() == Ids{12, 2});
    drag(4, 3);// 121 is in 12
    CHECK(moved.size() == 1);

    // What the program says is no news to it.
    const auto count = told.size();
    tree.setSelection({1, 2});
    tree.setSelected(11);
    CHECK(tree.selection() == Ids{11});
    CHECK(told.size() == count);

    // Unasked, it is one at a time as ever.
    tree.setMultiple(false);
    click(doc, at(4), 0, kControl);
    CHECK(tree.selection() == Ids{2});
    click(doc, at(1), 0, kShift);
    CHECK(tree.selection() == Ids{11});
}

TEST_CASE("a tree in a panel has the panel's room, and a press in it leaves it where it is") {

    ui::Document doc(400, 400);
    auto& panel = doc.add<ui::Panel>("Scene");
    panel.setStyle("left: 0; top: 0; width: 200px; height: 300px");
    auto& note = panel.body().add<ui::Element>();
    note.setStyle("height: 40px");
    auto& tree = panel.body().add<ui::Tree>();
    tree.setRowHeight(20.f);
    tree.setChildren([](ui::Tree::Id id) {
        std::vector<ui::Tree::Id> ids;
        for (int i = 1; id == 0 && i <= 500; ++i) ids.push_back(i);
        return ids;
    });
    tree.setRow([](ui::Tree::Id id, ui::Tree::Row& row) { row.text = std::to_string(id); });
    ui::Tree::Id selected = 0;
    tree.onSelect([&](ui::Tree::Id id) { selected = id; });
    settle(doc);

    CHECK(note.bounds().h == Approx(40));
    CHECK(tree.bounds().h < 260.f);
    CHECK(tree.bounds().bottom() <= panel.bounds().bottom());
    CHECK(tree.children().size() < 30);// of 500 rows

    for (const float to : {0.f, 1234.f, 9000.f, 10000.f}) {
        tree.scrollTo(to);
        doc.focus(nullptr);
        settle(doc);
        const float before = tree.scrollOffset();
        click(doc, Vector2(60.f, tree.bounds().y + 90.f));
        CHECK(selected == static_cast<ui::Tree::Id>((before + 90.f) / 20.f) + 1);
        CHECK(tree.scrollOffset() == Approx(before));
        CHECK(panel.body().scrollOffset() == 0.f);
        CHECK(doc.focused() == &tree);
    }
}

TEST_CASE("things in a tree are renamed in their place") {

    ui::Document doc(300, 400);
    Things things;
    auto& tree = doc.add<ui::Tree>();
    things.attach(tree);
    tree.onRename([&](Id id, const std::string& name) { things.names[id] = name; });
    settle(doc);

    click(doc, *tree.row(1));
    press(doc, Key::F2);
    REQUIRE(dynamic_cast<ui::TextField*>(doc.focused()));
    type(doc, "ground");
    press(doc, Key::ENTER);
    CHECK(things.names[2] == "ground");
    CHECK(shown(tree) == "robot ground");
    CHECK(doc.focused() == &tree);// the arrows go on from there

    press(doc, Key::F2);
    type(doc, "nothing");
    press(doc, Key::ESCAPE);
    CHECK(things.names[2] == "ground");
    CHECK(shown(tree) == "robot ground");

    // Leaving it is as good as Enter.
    tree.rename(121);
    settle(doc);
    CHECK(shown(tree) == "robot base arm hand ground");
    type(doc, "fist");
    click(doc, *tree.row(0));
    CHECK(things.names[121] == "fist");
    CHECK(tree.selected() == 1);
}

TEST_CASE("a name being typed in a tree is kept when it goes out of sight, and dropped with its thing") {

    ui::Document doc(300, 200);
    Ids ids;
    for (Id i = 1; i <= 500; ++i) ids.push_back(i);
    std::vector<std::pair<Id, std::string>> renamed;
    std::vector<std::pair<Id, Id>> moved;
    auto& tree = doc.add<ui::Tree>();
    tree.setStyle("height: 200px");
    tree.setChildren([&](Id id) { return id == 0 ? ids : Ids{}; });
    tree.setRow([](Id id, ui::Tree::Row& row) { row.text = std::to_string(id); });
    tree.onRename([&](Id id, const std::string& name) { renamed.emplace_back(id, name); });
    tree.setMovable([&](Id what, Id onto) { moved.emplace_back(what, onto); });
    settle(doc);

    tree.rename(3);
    settle(doc);
    type(doc, "typed");
    tree.scrollTo(5000);
    settle(doc);
    CHECK(renamed == std::vector<std::pair<Id, std::string>>{{3, "typed"}});
    CHECK_FALSE(doc.wantsKeyboard());

    tree.scrollTo(0);
    settle(doc);
    tree.rename(2);
    settle(doc);
    type(doc, "gone");
    std::erase(ids, 2);
    settle(doc);
    CHECK(renamed.size() == 1);
    const auto from = tree.row(0)->bounds().center(), to = tree.row(1)->bounds().center();
    doc.pointerMove(from);
    doc.pointerDown();
    doc.pointerMove({from.x, from.y + 6});
    doc.pointerMove(to);
    doc.pointerUp();
    CHECK(moved == std::vector<std::pair<Id, Id>>{{1, 3}});
}

TEST_CASE("things in a tree are dragged into each other") {

    ui::Document doc(300, 400);
    Things things;
    auto& tree = doc.add<ui::Tree>();
    tree.setStyle("height: 400px");
    things.attach(tree);
    tree.setOpenLevels(3);
    tree.setMovable([&](Id what, Id onto) { things.move(what, onto); });
    settle(doc);
    REQUIRE(shown(tree) == "robot base arm hand floor");

    const auto drag = [&](size_t from, const Vector2& to, bool let = true) {
        doc.pointerMove(tree.row(from)->bounds().center());
        doc.pointerDown();
        doc.pointerMove({to.x, to.y - 3.f});
        doc.pointerMove(to);
        doc.update(0.f);
        if (!let) return;
        doc.pointerUp();
        settle(doc);
    };
    drag(4, tree.row(2)->bounds().center(), false);
    CHECK(doc.dragged());
    CHECK(tree.row(2)->hasClass("ui-drop"));
    doc.pointerUp();
    settle(doc);
    CHECK_FALSE(doc.dragged());
    CHECK(things.in[12] == Ids{121, 2});

    // Not into itself or what it holds.
    drag(0, tree.row(2)->bounds().center());
    CHECK(things.in[0] == Ids{1});
    // To the space below: to the outside.
    drag(3, {100, 380});
    CHECK(things.in[0] == Ids{1, 121});
    // Escape lets it stay.
    drag(1, tree.row(4)->bounds().center(), false);
    press(doc, Key::ESCAPE);
    CHECK_FALSE(doc.dragged());
    doc.pointerUp();
    CHECK(things.in[1] == Ids{11, 12});
}

TEST_CASE("things are dragged between elements, into the scene, and from outside") {

    ui::Document doc(400, 300);
    auto& asset = doc.add<ui::Label>("wood.png");
    asset.setStyle("position: absolute; left: 0; top: 0; width: 80px; height: 20px");
    asset.setDraggable([] { return ui::DragData{"image", std::string("wood.png"), "wood.png"}; });
    std::string slot, scene;
    auto& target = doc.add<ui::Element>();
    target.setStyle("position: absolute; left: 200px; top: 0; width: 80px; height: 80px");
    target.onDrop("image", [&](const ui::DragData& d) { slot = std::any_cast<std::string>(d.value); });
    doc.onDropInScene([&](const ui::DragData& d) { scene = d.label; });
    int clicks = 0;
    asset.onClick([&] { ++clicks; });
    settle(doc);

    const auto drag = [&](const Vector2& to) {
        doc.pointerMove({10, 10});
        doc.pointerDown();
        doc.pointerMove({30, 10});
        doc.pointerMove(to);
        doc.update(0.f);
        doc.pointerUp();
        settle(doc);
    };
    drag({240, 40});
    CHECK(slot == "wood.png");
    CHECK(scene.empty());
    drag({240, 200});
    CHECK(scene == "wood.png");
    CHECK(clicks == 0);
    click(doc, {10, 10});
    CHECK(clicks == 1);

    doc.pointerMove({240, 40});
    CHECK(doc.drop({"image", std::string("from the desktop"), ""}));
    CHECK(slot == "from the desktop");
    CHECK_FALSE(doc.drop({"model", std::string("no"), ""}));
}

// ---- Text ------------------------------------------------------------------------------------

TEST_CASE("typing is undone by the word and done again") {

    ui::Document doc(400, 300);
    std::string text = "start";
    auto& field = doc.add<ui::TextField>();
    field.bind(text);
    settle(doc);
    field.focus();
    press(doc, Key::END);
    type(doc, " one two");
    CHECK(text == "start one two");
    press(doc, Key::Z, ui::InputEvent::Control);
    CHECK(text == "start one ");
    press(doc, Key::Z, ui::InputEvent::Control);
    CHECK(text == "start ");
    press(doc, Key::Z, ui::InputEvent::Control);
    CHECK(text == "start");
    CHECK_FALSE(field.undo());
    press(doc, Key::Y, ui::InputEvent::Control);
    press(doc, Key::Z, ui::InputEvent::Control | ui::InputEvent::Shift);
    press(doc, Key::Y, ui::InputEvent::Control);
    CHECK(text == "start one two");
    CHECK_FALSE(field.redo());

    // What replaced a selection gives it back.
    field.select(0, 5);
    type(doc, "x");
    CHECK(text == "x one two");
    field.undo();
    CHECK(text == "start one two");
    CHECK(field.selectedText() == "start");

    // After the program has changed it, there is nothing to go back to.
    text = "new";
    settle(doc);
    CHECK_FALSE(field.undo());

    field.setReadOnly(true);
    type(doc, "y");
    CHECK(text == "new");
}

TEST_CASE("what is selected stays if the clipboard has no text, and AltGr types") {

    ui::Document doc(400, 300);
    auto& field = doc.add<ui::TextField>("abc");
    settle(doc);
    field.focus();
    field.selectAll();
    doc.setClipboard("");
    press(doc, Key::V, ui::InputEvent::Control);
    CHECK(field.text() == "abc");
    press(doc, Key::END);
    press(doc, Key::A, ui::InputEvent::Control | ui::InputEvent::Alt);
    doc.text(U'\u0105');
    CHECK(field.text() == "abc\xC4\x85");
}

TEST_CASE("a field goes with a program that writes to its variable") {

    ui::Document doc(400, 300);
    std::string text = "old";
    auto& field = doc.add<ui::TextField>();
    field.bind(text);
    settle(doc);
    field.focus();
    text = "new";
    settle(doc);
    press(doc, Key::ESCAPE);// nothing was typed
    CHECK(text == "new");

    // A setter that makes capitals of what is typed leaves the caret where it is.
    std::string capitals = "ABC";
    auto& other = doc.add<ui::TextField>();
    other.bind({[&] { return capitals; }, [&](const std::string& now) {
                    capitals = now;
                    for (char& c : capitals) {
                        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
                    }
                }});
    settle(doc);
    other.focus();
    press(doc, Key::HOME);
    type(doc, "x");
    type(doc, "y");
    CHECK(capitals == "XYABC");
}

TEST_CASE("text of many lines: lines, columns, selections and the clipboard") {

    ui::Document doc(400, 300);
    std::string text = "first\nsecond line\n\nlast";
    auto& area = doc.add<ui::TextArea>();
    area.bind(text);
    area.setStyle("height: 120px");
    settle(doc);
    area.focus();
    CHECK(area.lineCount() == 4);
    CHECK(area.line() == 0);

    press(doc, Key::END);
    CHECK(area.column() == 5);
    press(doc, Key::DOWN);
    CHECK(area.line() == 1);
    const size_t column = area.column();
    CHECK(column >= 3);
    press(doc, Key::DOWN);
    CHECK(area.line() == 2);
    CHECK(area.column() == 0);
    press(doc, Key::UP);
    CHECK(area.column() == column);// it remembers how far across it was
    press(doc, Key::HOME, ui::InputEvent::Control);
    CHECK(area.caret() == 0);

    press(doc, Key::END, ui::InputEvent::Control | ui::InputEvent::Shift);
    CHECK(area.selectedText() == text);
    press(doc, Key::X, ui::InputEvent::Control);
    CHECK(text.empty());
    doc.setClipboard("a\r\nb\rc\td");
    press(doc, Key::V, ui::InputEvent::Control);
    CHECK(text == "a\nb\nc\td");
    press(doc, Key::ENTER);
    type(doc, "e");
    CHECK(text == "a\nb\nc\td\ne");
    press(doc, Key::Z, ui::InputEvent::Control);
    press(doc, Key::Z, ui::InputEvent::Control);
    CHECK(text == "a\nb\nc\td");

    // The pointer.
    const auto page = area.children()[0]->bounds();
    click(doc, {page.x + 1, page.y + page.h * 0.5f});
    CHECK(area.line() == 1);
    CHECK(area.column() == 0);
}

TEST_CASE("long lines are broken between words, and Up and Down go by what is seen") {

    ui::Document doc(200, 300);
    auto& area = doc.add<ui::TextArea>("the quick brown fox jumps over the lazy dog and runs away from it");
    area.setStyle("width: 120px");
    settle(doc);
    area.focus();
    CHECK(area.lineCount() == 1);
    const float height = area.children()[0]->bounds().h;
    CHECK(height > 60);
    size_t last = 0;
    for (int i = 0; i < 3; ++i) {
        press(doc, Key::DOWN);
        REQUIRE(area.caret() > last);
        CHECK(area.text()[area.caret() - 1] == ' ');
        last = area.caret();
    }
    press(doc, Key::END);
    CHECK(area.caret() > last);
    CHECK(area.caret() < area.text().size());
    area.setStyle("width: 190px");
    settle(doc);
    CHECK(area.children()[0]->bounds().h < height);
}

TEST_CASE("code is indented, numbered, scrolled and marked") {

    ui::Document doc(400, 200);
    std::string code = "class A:\n    def f(self):";
    auto& area = doc.add<ui::TextArea>();
    area.bind(code).setCode();
    area.setStyle("height: 150px");
    settle(doc);
    area.focus();
    press(doc, Key::END, ui::InputEvent::Control);
    press(doc, Key::ENTER);
    type(doc, "pass");
    CHECK(code == "class A:\n    def f(self):\n        pass");
    press(doc, Key::ENTER);
    press(doc, Key::TAB, ui::InputEvent::Shift);
    type(doc, "x");
    CHECK(code == "class A:\n    def f(self):\n        pass\n    x");
    // A word at a time, and not past the beginning of the line.
    press(doc, Key::BACKSPACE, ui::InputEvent::Control);
    press(doc, Key::BACKSPACE, ui::InputEvent::Control);
    CHECK(code == "class A:\n    def f(self):\n        pass\n");
    area.undo();
    area.undo();
    CHECK(code == "class A:\n    def f(self):\n        pass\n    x");
    press(doc, Key::END);
    press(doc, Key::HOME);
    CHECK(area.column() == 4);
    press(doc, Key::HOME);
    CHECK(area.column() == 0);

    area.selectAll();
    press(doc, Key::TAB);
    CHECK(code == "    class A:\n        def f(self):\n            pass\n        x");
    press(doc, Key::TAB, ui::InputEvent::Shift);
    CHECK(code == "class A:\n    def f(self):\n        pass\n    x");
    CHECK(doc.focused() == &area);

    // Of a long one, what is seen is drawn, and the caret stays in sight.
    std::string all;
    for (int i = 0; i < 5000; ++i) all += "line_" + std::to_string(i) + " = 1\n";
    code = all;
    settle(doc);
    press(doc, Key::END, ui::InputEvent::Control);
    CHECK(area.line() == 5000);
    CHECK(doc.update(0.f).primitives.size() < 600);
    CHECK(area.scrollOffset() > 80000);
    area.goToLine(0);
    settle(doc);
    CHECK(area.scrollOffset() == 0);
    const auto before = doc.update(0.f).primitives.size();
    area.setMarkedLine(1);
    CHECK(doc.update(0.f).primitives.size() == before + 1);
    press(doc, Key::PAGE_DOWN);
    CHECK(area.line() > 3);
}

TEST_CASE("text that becomes code has its lines whole") {

    ui::Document doc(300, 300);
    auto& area = doc.add<ui::TextArea>("the quick brown fox jumps over the lazy dog and runs away from it");
    area.setStyle("width: 120px; font-size: 14px");
    settle(doc);
    const float wrapped = area.children()[0]->bounds().h;
    area.setCode();
    settle(doc);
    CHECK(area.children()[0]->bounds().h < wrapped * 0.5f);
}

TEST_CASE("a page of text fills what it is given, and scrolls by itself") {

    ui::Document doc(500, 300);
    auto& panel = doc.add<ui::Panel>("Output");
    panel.setStyle("left: 0; top: 0; width: 500px; height: 300px; max-height: none");
    auto& tabs = panel.body().add<ui::Tabs>();
    tabs.setStyle("flex: 1");
    auto& page = tabs.addPage("a.py");
    page.setStyle("flex: 1");
    std::string code;
    for (int i = 0; i < 100; ++i) code += "line\n";
    auto& area = page.add<ui::TextArea>(code);
    area.setCode().setStyle("flex: 1");
    settle(doc);
    CHECK(panel.body().scrollOffset() == 0);
    CHECK(area.bounds().bottom() <= 300);
    CHECK(area.bounds().h > 150);
    CHECK(area.children()[0]->bounds().h > 1000);
    area.focus();
    press(doc, Key::END, ui::InputEvent::Control);
    CHECK(area.scrollOffset() > 1000);
    CHECK(panel.body().scrollOffset() == 0);
    CHECK(tabs.children()[0]->bounds().y > 0);
}

TEST_CASE("a textarea in markup keeps its text as it is written") {

    ui::Document doc(400, 300);
    doc.load("<textarea id=\"a\" code>\nif a &lt; b:\n    <b>\n</textarea><p id=\"after\">after</p>");
    auto* area = doc.find<ui::TextArea>("a");
    REQUIRE(area);
    CHECK(area->text() == "if a < b:\n    <b>\n");
    CHECK(area->hasClass("ui-code"));
    CHECK(doc.find("after"));
}

TEST_CASE("a dialog that is opened again has the keyboard again") {

    ui::Document doc(800, 600);
    const auto dialog = std::make_shared<ui::Dialog>("Save as");
    std::string name = "scene";
    auto& field = dialog->textField("Name", name);
    for (int i = 0; i < 2; ++i) {
        doc.openDialog(dialog);
        settle(doc);
        CHECK(doc.focused() == &field);
        press(doc, Key::ESCAPE);
        CHECK_FALSE(doc.dialog());
    }
}

// ---- Surfaces -----------------------------------------------------------------------------------

namespace {

    class Window: public PeripheralsEventSource {
    public:
        [[nodiscard]] WindowSize size() const override { return {400, 300}; }
        void move(float x, float y) { onMouseMoveEvent({x, y}); }
        void down(float x, float y, int button = 0) { onMousePressedEvent(button, {x, y}, MouseAction::PRESS); }
        void up(float x, float y, int button = 0) { onMousePressedEvent(button, {x, y}, MouseAction::RELEASE); }
        void press(Key key) { onKeyEvent({key, 0, 0}, KeyAction::PRESS); }
        void release(Key key) { onKeyEvent({key, 0, 0}, KeyAction::RELEASE); }
        void turn(float notches) { onMouseWheelEvent({0.f, notches}); }
    };

}// namespace

TEST_CASE("what hears of the wheel and the pointer hears of the keys held with them") {

    Window window;
    PerspectiveCamera camera(90, 4.f / 3.f, 0.1f, 100);
    camera.position.z = 1;
    camera.updateMatrixWorld();

    using Type = ui::InputEvent::Type;
    int seen = -1;
    const auto listen = [&](ui::Document& doc) {
        doc.root().setStyle("pointer-events: auto");
        auto& all = doc.add<ui::Element>();
        all.setStyle("position: absolute; left: 0; top: 0; width: 400px; height: 300px");
        for (const auto type : {Type::PointerDown, Type::PointerMove, Type::PointerUp, Type::Wheel}) {
            all.on(type, [&](ui::InputEvent& e) { seen = e.mods; });
        }
    };
    const auto check = [&](int mods) {
        for (const auto& act : std::vector<std::function<void()>>{
                     [&] { window.move(200, 150); }, [&] { window.down(200, 150); },
                     [&] { window.up(200, 150); }, [&] { window.turn(1); }}) {
            seen = -1;
            act();
            CHECK(seen == mods);
        }
    };
    const auto both = [&] {
        check(0);
        window.press(Key::LEFT_SHIFT);
        check(ui::InputEvent::Shift);
        window.release(Key::LEFT_SHIFT);
    };

    SECTION("over the window") {
        ui::Document doc(window);
        listen(doc);
        doc.update(0.f);
        both();
    }
    SECTION("on a surface") {
        ui::Surface screen(200, 100, 1);
        listen(screen.ui());
        screen.update(0.f);
        screen.mesh()->updateMatrixWorld();
        screen.usePointer(window, camera);
        both();
    }
}

TEST_CASE("a surface and the pointer beside it") {

    // 1 x 0.5 at the origin, so it is 150 x 75 in the middle of the window.
    Window window;
    PerspectiveCamera camera(90, 4.f / 3.f, 0.1f, 100);
    camera.position.z = 1;
    camera.updateMatrixWorld();
    ui::Surface screen(200, 100, 1);
    int clicks = 0, keys = 0;
    float v = 0.f;
    window.onKeyPressed([&](KeyEvent) { ++keys; });
    screen.ui().add<ui::Button>("Go", [&] { ++clicks; }).setStyle("position: absolute; right: 0; bottom: 0; width: 50px; height: 30px");
    screen.ui().add<ui::Select>(std::vector<std::string>{"a", "b"}).setStyle("position: absolute; left: 0; bottom: 0; width: 80px; height: 24px");
    auto& slider = screen.ui().add<ui::Slider>(0.f, 10.f, 0.f);
    slider.setStyle("position: absolute; left: 0; top: 0; width: 100px; height: 20px");
    slider.bind(v);
    screen.update(0.f);
    screen.mesh()->updateMatrixWorld();
    screen.usePointer(window, camera);

    // Let go of off the panel, it is no click.
    window.move(270, 183);
    window.down(270, 183);
    window.move(390, 290);
    window.up(390, 290);
    CHECK(clicks == 0);

    // A press in the scene closes what is open, and the keys are the scene's.
    window.move(140, 183);
    window.down(140, 183);
    window.up(140, 183);
    screen.update(0.f);
    REQUIRE(screen.ui().popup());
    window.down(390, 290);
    window.up(390, 290);
    CHECK_FALSE(screen.ui().popup());
    window.press(Key::W);
    CHECK(keys == 1);

    // Another button, pressed and let go of during a drag, does not end it, and the first does.
    window.move(135, 120);
    window.down(135, 120);
    window.down(135, 120, 1);
    window.up(135, 120, 1);
    window.move(160, 120);
    const float dragged = v;
    CHECK(dragged > 1.f);
    window.up(160, 120);
    window.move(185, 120);
    CHECK(v == dragged);
}

// ---- Tabs ---------------------------------------------------------------------------------------

TEST_CASE("a tab is closed by its cross, if it may") {

    ui::Document doc(500, 300);
    auto& tabs = doc.add<ui::Tabs>();
    bool may = false;
    tabs.addPage("Console").label("log");
    auto& script = tabs.addPage("a.py", [&] { return may; });
    tabs.addPage("b.py", [] { return true; });
    settle(doc);
    auto& bar = *tabs.children()[0];
    click(doc, *bar.children()[1]->children()[0]);
    CHECK(tabs.selected() == 1);
    const auto cross = [&](size_t i) -> ui::Element& { return *bar.children()[i]->children()[1]; };
    click(doc, cross(1));
    CHECK(tabs.count() == 3);
    may = true;
    tabs.setPageName(script, "a.py *");
    settle(doc);
    CHECK(bar.children()[1]->children()[0]->text() == "a.py *");
    click(doc, cross(1));
    CHECK(tabs.count() == 2);
    CHECK(tabs.selected() == 1);
    // The one in front stays there when one after it goes.
    click(doc, *bar.children()[0]);
    click(doc, cross(1));
    CHECK(tabs.count() == 1);
    CHECK(tabs.selected() == 0);
}

// ---- Docked panels that share a place, and the layout as text -----------------------------------

namespace {

    using At = ui::Dock::Side;
    using Panels = std::vector<ui::Panel*>;

    // The tab with that text; there is one.
    ui::Element& tabOf(ui::Element& in, const std::string& text) {
        ui::Element* found = nullptr;
        const std::function<void(ui::Element&)> look = [&](ui::Element& e) {
            if (e.type() == "tab" && e.visible() && e.text() == text) found = &e;
            for (const auto& c : e.children()) {
                if (c->visible()) look(*c);
            }
        };
        look(in);
        REQUIRE(found);
        return *found;
    }

    // In steps, as a hand does it, with the button still down at the end.
    void pull(ui::Document& doc, const Vector2& from, const std::vector<Vector2>& through) {
        doc.pointerMove(from);
        doc.pointerDown(0);
        settle(doc);
        Vector2 at = from;
        for (const auto& to : through) {
            for (int i = 1; i <= 4; ++i) {
                const float t = static_cast<float>(i) / 4.f;
                doc.pointerMove({at.x + (to.x - at.x) * t, at.y + (to.y - at.y) * t});
                settle(doc, 2);
            }
            at = to;
        }
    }

    void drop(ui::Document& doc) {
        doc.pointerUp(0);
        settle(doc);
        doc.update(0.25f);
        doc.update(0.25f);
    }

    // Three panels at the left, one at the right and one below.
    struct Desk {
        ui::Document doc{1000, 600};
        ui::Dock& dock{doc.add<ui::Dock>()};
        ui::Panel &a{dock.addPanel("A")}, &b{dock.addPanel("B")}, &c{dock.addPanel("C")};
        ui::Panel &r{dock.addPanel("R", At::Right)}, &low{dock.addPanel("Low", At::Bottom)};

        Desk() {
            for (auto* p : {&a, &b, &c, &r, &low}) p->label("in " + p->title().text());
            settle(doc);
        }
        // What is shown of a panel, if it is.
        [[nodiscard]] bool seen(ui::Panel& p) {
            for (const ui::Element* e = &p; e; e = e->parent()) {
                if (!e->visible()) return false;
            }
            const auto& text = *p.body().children().front();
            return p.bounds().contains(text.bounds().center()) && doc.elementAt(p.bounds().center());
        }
        static Vector2 title(ui::Panel& p) { return {p.bounds().x + 40, p.bounds().y + 18}; }
    };

}// namespace

TEST_CASE("a panel put on another shares its place, with a tab for each") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;
    const ui::Rect place = b.bounds();

    dock.dock(a, b);
    settle(doc);
    CHECK(dock.sharing(a) == Panels{&b, &a});
    CHECK(dock.panels(At::Left) == Panels{&b, &a, &c});
    CHECK(dock.sideOf(a) == At::Left);
    CHECK(dock.selected(a));// what was moved is in front
    CHECK_FALSE(dock.selected(b));
    CHECK(d.seen(a));
    CHECK_FALSE(d.seen(b));
    CHECK(dock.sharing(c) == Panels{&c});
    CHECK(dock.selected(c));

    // A press on the other tab. The place keeps its height, whatever is in it.
    const float height = a.parent()->parent()->parent()->bounds().h;
    CHECK(height == Approx(place.h).margin(1));
    for (int i = 0; i < 5; ++i) b.label("more");
    int told = 0;
    dock.onChange([&] { ++told; });
    click(doc, tabOf(dock, "B"));
    CHECK(told == 1);
    CHECK(d.seen(b));
    CHECK_FALSE(d.seen(a));
    CHECK(b.parent()->parent()->parent()->bounds().h == Approx(height));
    click(doc, tabOf(dock, "B"));
    CHECK(told == 1);// it was in front already

    // A title that changes, and a panel that is hidden and shown.
    b.setText("Beta");
    settle(doc);
    CHECK(tabOf(dock, "Beta").bounds().w > 0);
    b.setVisible(false);
    settle(doc);
    CHECK(d.seen(a));
    b.setVisible(true);
    settle(doc);
    CHECK_FALSE(dock.selected(b));// it does not push itself to the front
    a.setVisible(false);
    b.setVisible(false);
    settle(doc);
    CHECK(c.bounds().y == Approx(0));// nothing to show, no place
    a.setVisible(true);
    b.setVisible(true);
    settle(doc);

    // With the keys.
    tabOf(dock, "Beta").focus();
    press(doc, Key::ENTER);
    CHECK(dock.selected(b));
}

TEST_CASE("a place with one panel left has no tabs") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;
    const ui::Rect before = b.bounds();

    dock.dock(a, b);
    settle(doc);
    dock.dock(a, At::Right);
    settle(doc);
    CHECK(dock.panels(At::Left) == Panels{&b, &c});
    CHECK(dock.panels(At::Right) == Panels{&r, &a});
    CHECK(b.title().bounds().h > 20);
    CHECK(b.bounds().h == Approx(before.h).margin(1));

    // One that the program takes away.
    auto& extra = dock.addPanel("Extra", b);
    auto& other = dock.addPanel("Other", b);
    CHECK(dock.selected(b));// a new one does not come to the front
    CHECK(dock.sharing(b) == Panels{&b, &extra, &other});
    settle(doc);
    extra.remove();
    other.remove();
    settle(doc);
    CHECK(dock.sharing(b) == Panels{&b});
    CHECK(dock.panels(At::Left) == Panels{&b, &c});
    CHECK(d.seen(b));

    dock.addPanel("Extra", b);
    dock.clear();
    settle(doc);
    CHECK(dock.panels(At::Left).empty());
}

TEST_CASE("panels are dragged into tabs, along them and out again") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;

    // On the middle of another one, and on a title.
    pull(doc, Desk::title(a), {{600, 250}, r.bounds().center()});
    CHECK(dock.sideOf(a) == At::None);
    drop(doc);
    CHECK(dock.sharing(r) == Panels{&r, &a});
    CHECK(d.seen(a));
    CHECK(dock.center().bounds().w == Approx(400));

    pull(doc, Desk::title(b), {{600, 250}, tabOf(dock, "R").bounds().center()});
    drop(doc);
    // Left of the middle of R's tab or right of it; here it is the middle.
    CHECK(dock.sharing(r).size() == 3);
    dock.dock(b, r, 2);
    settle(doc);
    REQUIRE(dock.sharing(r) == Panels{&r, &a, &b});

    // Along the bar the tabs change places, and nothing floats.
    const auto at = [&](const char* name) { return tabOf(dock, name).bounds().center(); };
    pull(doc, at("B"), {{tabOf(dock, "R").bounds().x + 2, at("R").y}});
    CHECK(dock.sharing(r) == Panels{&b, &r, &a});
    CHECK(dock.sideOf(b) == At::Right);
    drop(doc);
    CHECK(dock.sharing(r) == Panels{&b, &r, &a});
    CHECK(dock.selected(b));

    // Pulled off it, the panel comes along, and the others stay.
    pull(doc, at("R"), {{500, 250}});
    CHECK(dock.sideOf(r) == At::None);
    CHECK(r.hasClass("ui-moving"));
    CHECK(r.bounds().contains({500, 250}));
    pull(doc, {500, 250}, {{520, 260}});// the same press goes on
    CHECK(r.bounds().contains({520, 260}));
    drop(doc);
    CHECK(dock.sideOf(r) == At::None);
    CHECK_FALSE(r.hasClass("ui-moving"));
    CHECK(dock.sharing(a) == Panels{&b, &a});
    CHECK(d.seen(r));

    // Back between the two tabs.
    const ui::Rect second = tabOf(dock, "A").bounds();
    pull(doc, Desk::title(r), {{600, 300}, {second.x + 3, second.center().y}});
    drop(doc);
    CHECK(dock.sharing(a) == Panels{&b, &r, &a});

    // By the empty part of the bar, all of them.
    const ui::Rect last = tabOf(dock, "A").bounds();
    pull(doc, {last.right() + 30, last.center().y}, {{500, 250}});
    drop(doc);
    CHECK(dock.sideOf(a) == At::None);
    CHECK(dock.sharing(a) == Panels{&b, &r, &a});
    CHECK(dock.panels(At::Right).empty());
    CHECK(dock.panels(At::None) == Panels{&b, &r, &a});

    // And on another panel they are all its neighbours.
    const ui::Rect end = tabOf(dock, "A").bounds();
    pull(doc, {end.right() + 30, end.center().y}, {{500, 300}, low.bounds().center()});
    drop(doc);
    CHECK(dock.sharing(low) == Panels{&low, &b, &r, &a});
    CHECK(dock.selected(r));// the one that was in front is still
    CHECK(dock.panels(At::None).empty());
    settle(doc);
}

TEST_CASE("near its border a panel is next to another, and over one that floats it only lies") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;

    pull(doc, Desk::title(a), {{600, 250}, {150, 3}});// B has moved to the top meanwhile
    drop(doc);
    CHECK(dock.panels(At::Left) == Panels{&a, &b, &c});
    CHECK(dock.sharing(a) == Panels{&a});
    pull(doc, Desk::title(a), {{600, 250}, {150.f, c.bounds().bottom() - 20}});
    drop(doc);
    CHECK(dock.panels(At::Left) == Panels{&b, &c, &a});
    CHECK(dock.sharing(a) == Panels{&a});

    // One that floats takes another by its title.
    dock.undock(b, {400, 100});
    dock.undock(c, {320, 250});
    settle(doc);
    pull(doc, Desk::title(c), {{b.bounds().center().x, b.bounds().bottom() - 8}});
    drop(doc);
    CHECK(dock.sharing(b) == Panels{&b});
    pull(doc, Desk::title(c), {{600, 350}, Desk::title(b)});
    drop(doc);
    CHECK(dock.sharing(b) == Panels{&b, &c});
    CHECK(dock.sideOf(b) == At::None);

    // It is pulled larger and folded as one panel is.
    ui::Element& place = *b.parent()->parent()->parent();
    const ui::Rect box = place.bounds();
    pull(doc, {box.right() - 1, box.center().y}, {{box.right() + 59, box.center().y}});
    drop(doc);
    CHECK(place.bounds().w == Approx(box.w + 60));
    const auto bar = tabOf(dock, "B").bounds();
    doc.pointerMove({bar.right() + 60, bar.center().y});
    for (int i = 0; i < 2; ++i) {
        doc.pointerDown(0);
        doc.pointerUp(0);
    }
    settle(doc);
    CHECK(place.bounds().h < 45);
    CHECK_FALSE(d.seen(c));
}

TEST_CASE("a panel with a title on the root moves by it and folds by its arrow, unless told not to") {

    ui::Document doc(900, 600);
    auto& floating = doc.add<ui::Panel>("Floating");
    floating.label("text");
    auto& still = doc.add<ui::Panel>("Still");
    still.setMovable(false).setCollapsible(false);
    still.setStyle("left: 400px");
    still.label("text");
    auto& bare = doc.add<ui::Panel>();
    bare.setStyle("top: 300px");
    bare.label("no title");
    settle(doc);
    CHECK(floating.movable());
    CHECK(floating.collapsible());
    CHECK(floating.hasClass("ui-foldable"));
    CHECK_FALSE(still.movable());
    CHECK_FALSE(still.collapsible());
    CHECK_FALSE(still.hasClass("ui-foldable"));
    CHECK_FALSE(bare.movable());
    CHECK_FALSE(bare.collapsible());

    // The arrow folds it and unfolds it; a double click on it is the two clicks.
    const auto title = floating.title().bounds();
    const Vector2 arrow{title.x + 12, title.center().y};
    click(doc, arrow);
    settle(doc);
    CHECK(floating.collapsed());
    CHECK(floating.bounds().h == Approx(title.h + 2).margin(1));
    click(doc, arrow);
    settle(doc);
    CHECK_FALSE(floating.collapsed());

    // Past the arrow, the title moves it.
    const auto before = floating.bounds();
    doc.pointerMove({title.x + 100, title.center().y});
    doc.pointerDown();
    doc.pointerMove({title.x + 150, title.center().y + 20});
    doc.pointerUp();
    settle(doc);
    CHECK(floating.bounds().x == Approx(before.x + 50).margin(0.01));
    CHECK(floating.bounds().y == Approx(before.y + 20).margin(0.01));

    // Told not to, it stays where it is and as it is.
    const auto fixed = still.bounds();
    const Vector2 on{still.title().bounds().x + 100, still.title().bounds().center().y};
    click(doc, on);
    click(doc, on);
    doc.pointerMove(on);
    doc.pointerDown();
    doc.pointerMove({on.x + 50, on.y + 20});
    doc.pointerUp();
    settle(doc);
    CHECK_FALSE(still.collapsed());
    CHECK(still.bounds().x == fixed.x);
    CHECK(still.bounds().y == fixed.y);

    // In a dock it is the dock's, and has no arrow.
    ui::Document docked(900, 600);
    auto& dock = docked.add<ui::Dock>();
    auto& inside = dock.addPanel("Docked");
    settle(docked);
    CHECK_FALSE(inside.hasClass("ui-foldable"));
}

TEST_CASE("a panel put against the right edge stays against it when moved, and a shaky click moves nothing") {

    ui::Document doc(900, 600);
    auto& panel = doc.add<ui::Panel>("Right");
    panel.setStyle("left: auto; right: 0; top: 0; width: 280px");
    panel.label("text");
    settle(doc);
    CHECK(panel.bounds().right() == Approx(900).margin(0.5));

    // A click on the title that shook a pixel or two.
    const auto title = panel.title().bounds();
    const Vector2 on{title.x + 100, title.center().y};
    doc.pointerMove(on);
    doc.pointerDown();
    doc.pointerMove({on.x + 2, on.y + 1});
    doc.pointerUp();
    settle(doc);
    CHECK(panel.ownStyle("left") == "auto");
    CHECK(panel.bounds().right() == Approx(900).margin(0.5));

    // Moved 50 to the left and 30 down, then the window is made wider: it keeps its distance from the right edge.
    doc.pointerMove(on);
    doc.pointerDown();
    doc.pointerMove({on.x - 50, on.y + 30});
    doc.pointerUp();
    settle(doc);
    CHECK(panel.bounds().right() == Approx(850).margin(0.5));
    CHECK(panel.bounds().y == Approx(30).margin(0.5));
    doc.setSize(1200, 700);
    settle(doc);
    CHECK(panel.bounds().right() == Approx(1150).margin(0.5));
    CHECK(panel.bounds().y == Approx(30).margin(0.5));

    // Made narrower than where it is, it comes along with the edge.
    doc.setSize(500, 700);
    settle(doc);
    CHECK(panel.bounds().right() == Approx(450).margin(0.5));
}

TEST_CASE("a double click in a panel that has a tab does not fold it") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;
    // Where A's title was is the content of R now.
    dock.dock(r, a);
    settle(doc);
    doc.pointerMove({a.bounds().x + 200, a.bounds().y + 60});
    for (int i = 0; i < 2; ++i) {
        doc.pointerDown(0);
        doc.pointerUp(0);
    }
    settle(doc);
    CHECK_FALSE(r.collapsed());
    CHECK(d.seen(r));
}

TEST_CASE("the layout of a dock is written and read") {

    const auto arranged = [](Desk& d) {
        d.dock.dock(d.a, d.b);
        d.dock.dock(d.r, d.b, 0);
        d.dock.select(d.b);
        d.dock.undock(d.c, {350, 120});
        d.dock.setSideSize(At::Left, 260);
        settle(d.doc);
    };
    Desk first;
    arranged(first);
    // A border dragged, and a panel pulled larger.
    const ui::Rect side = first.b.bounds();
    pull(first.doc, {side.right(), 200.f}, {{side.right() + 70, 200.f}});
    drop(first.doc);
    const ui::Rect box = first.c.bounds();
    pull(first.doc, {box.right() - 3, box.bottom() - 3}, {{box.right() + 37, box.bottom() + 57}});
    drop(first.doc);
    CHECK(first.b.bounds().w == Approx(330).margin(1));

    const std::string text = first.dock.layout();
    INFO(text);

    Desk second;
    REQUIRE(second.dock.setLayout(text));
    settle(second.doc);
    CHECK(second.dock.sharing(second.b) == Panels{&second.r, &second.b, &second.a});
    CHECK(second.dock.selected(second.b));
    CHECK(second.dock.panels(At::Right).empty());
    CHECK(second.dock.panels(At::None) == Panels{&second.c});
    for (const auto& [was, is] : {std::pair{&first.b, &second.b}, std::pair{&first.c, &second.c}, std::pair{&first.low, &second.low}}) {
        CHECK(is->bounds().x == Approx(was->bounds().x).margin(0.2));
        CHECK(is->bounds().y == Approx(was->bounds().y).margin(0.2));
        CHECK(is->bounds().w == Approx(was->bounds().w).margin(0.2));
        CHECK(is->bounds().h == Approx(was->bounds().h).margin(0.2));
    }
    CHECK(second.dock.layout() == text);
    REQUIRE(second.dock.setLayout(text));// onto itself
    CHECK(second.dock.layout() == text);

    // Back to what the program began with.
    Desk third;
    const std::string original = third.dock.layout();
    arranged(third);
    CHECK(third.dock.layout() != original);
    REQUIRE(third.dock.setLayout(original));
    settle(third.doc);
    const Desk fresh;
    for (const auto& [is, as] : {std::pair{&third.a, &fresh.a}, std::pair{&third.b, &fresh.b}, std::pair{&third.c, &fresh.c}, std::pair{&third.low, &fresh.low}}) {
        CHECK(is->bounds().y == Approx(as->bounds().y));
        CHECK(is->bounds().h == Approx(as->bounds().h));
    }
}

TEST_CASE("a layout keeps what is folded, and the sizes for when it unfolds") {

    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;
    const ui::Rect border = a.bounds();
    pull(doc, {150.f, border.bottom()}, {{150.f, border.bottom() + 60}});
    drop(doc);
    const float height = a.bounds().h;
    CHECK(height == Approx(border.h + 60).margin(1));
    a.setCollapsed(true);
    settle(doc);

    Desk other;
    REQUIRE(other.dock.setLayout(dock.layout()));
    settle(other.doc);
    CHECK(other.a.collapsed());
    CHECK(other.a.bounds().h < 45);
    other.a.setCollapsed(false);
    settle(other.doc);
    CHECK(other.a.bounds().h == Approx(height).margin(0.2));

    // A double click on the border goes back to what it was without the file.
    const ui::Rect now = other.a.bounds();
    other.doc.pointerMove({150.f, now.bottom()});
    for (int i = 0; i < 2; ++i) {
        other.doc.pointerDown(0);
        other.doc.pointerUp(0);
    }
    settle(other.doc);
    CHECK(other.a.bounds().h == Approx(border.h));
}

TEST_CASE("a layout from another version of the program, or that is none") {

    Desk old;
    old.dock.dock(old.a, old.low);
    const std::string text = old.dock.layout();

    // B is gone, and there are two that the text does not know, one in a tab.
    Desk d;
    auto& [doc, dock, a, b, c, r, low] = d;
    b.remove();
    auto& added = dock.addPanel("New", At::Right);
    auto& beside = dock.addPanel("Beside C", c);
    settle(doc);
    REQUIRE(dock.setLayout(text));
    settle(doc);
    CHECK(dock.sharing(a) == Panels{&low, &a});
    CHECK(dock.panels(At::Right) == Panels{&r, &added});
    CHECK(dock.sharing(c) == Panels{&c, &beside});
    CHECK(dock.selected(c));

    const std::string before = dock.layout();
    for (const char* bad : {"", "{", "[]", "3", "{}", R"({"version": 1, "left": 5})", R"({"version": 1, "left": {"places": [{"panels": "A"}]}})",
                            R"({"version": 1, "floating": [{"x": 4}]})"}) {
        INFO(bad);
        CHECK_FALSE(dock.setLayout(bad));
        CHECK(dock.layout() == before);
    }
    // Numbers out of all reason do no harm.
    CHECK(dock.setLayout(R"({"version": 1, "left": {"size": -9, "places": [{"panels": ["C", "C", "none"], "size": 1e30}]},
                             "floating": [{"panels": ["R"], "x": 1e9, "y": -1e9, "width": 0}]})"));
    settle(doc);
    CHECK(dock.sideOf(r) == At::None);
    CHECK(dock.center().bounds().w >= 100);

    // Two panels of one name are told apart by an id.
    auto& one = dock.addPanel("Camera", At::Right);
    auto& two = dock.addPanel("Camera", At::Right);
    one.setId("front");
    two.setId("rear");
    dock.dock(two, At::Right, 0);
    const std::string named = dock.layout();
    dock.dock(one, At::Right, 0);
    REQUIRE(dock.setLayout(named));
    const auto right = dock.panels(At::Right);
    CHECK(right.front() == &two);
}

TEST_CASE("a dock remembers its layout in a file") {

    const auto folder = std::filesystem::temp_directory_path() / "threepp_dock_test";
    const auto file = folder / "deeper" / "layout.json";
    std::filesystem::remove_all(folder);
    {
        Desk d;
        d.dock.rememberIn(file);
        for (int i = 0; i < 4; ++i) d.doc.update(0.3f);
        CHECK_FALSE(std::filesystem::exists(file));// nothing has been changed
        pull(d.doc, Desk::title(d.a), {{600, 250}});
        for (int i = 0; i < 4; ++i) d.doc.update(0.3f);
        CHECK_FALSE(std::filesystem::exists(file));// not in the middle of it
        drop(d.doc);
        d.doc.update(0.3f);
        CHECK(std::filesystem::exists(file));
    }
    {
        Desk d;
        d.dock.rememberIn(file);
        settle(d.doc);
        CHECK(d.dock.sideOf(d.a) == At::None);
        d.dock.dock(d.a, d.low);// and the program ends right after
    }
    {
        Desk d;
        d.dock.rememberIn(file);
        CHECK(d.dock.sharing(d.low) == Panels{&d.low, &d.a});
    }
    {
        std::ofstream(file) << "not a layout";
        Desk d;
        const auto original = d.dock.layout();
        d.dock.rememberIn(file);
        CHECK(d.dock.layout() == original);
    }
    std::filesystem::remove_all(folder);
}

// ---- Scrolling sideways, and tables -------------------------------------------------------------

TEST_CASE("a colour mixed of two") {

    const auto is = [](const char* text, const ui::Rgba& wanted) {
        INFO(text);
        const auto c = ui::Rgba::parse(text);
        REQUIRE(c);
        CHECK(c->r == Approx(wanted.r).margin(0.002));
        CHECK(c->g == Approx(wanted.g).margin(0.002));
        CHECK(c->b == Approx(wanted.b).margin(0.002));
        CHECK(c->a == Approx(wanted.a).margin(0.002));
    };
    is("color-mix(in srgb, red, blue)", {0.5f, 0, 0.5f, 1});
    is("color-mix(in srgb, #ff0000 30%, rgb(0, 0, 255))", {0.3f, 0, 0.7f, 1});
    is("color-mix(in srgb, red, blue 30%)", {0.7f, 0, 0.3f, 1});
    is("color-mix(in srgb, rgba(255, 0, 0, 1) 35%, transparent)", {1, 0, 0, 0.35f});
    is("color-mix(in srgb, red 20%, blue 20%)", {0.5f, 0, 0.5f, 0.4f});
    for (const char* bad : {"color-mix()", "color-mix(in srgb, red)", "color-mix(in hsl, red, blue)", "color-mix(in srgb, red 120%, blue)", "color-mix(in srgb, 30%, blue)",
                            "color-mix(in srgb, red 0%, blue 0%)", "color-mix(in srgb, what, blue)"}) {
        INFO(bad);
        CHECK_FALSE(ui::Rgba::parse(bad));
    }

    ui::Document doc(100, 100);
    auto& e = doc.add<ui::Element>();
    e.setStyle("--mine: #00ff00; background: color-mix(in srgb, var(--mine) 50%, black)");
    settle(doc);
    CHECK(e.style().looks.background.g == Approx(0.5).margin(0.002));
}

TEST_CASE("what is wider than its place is scrolled sideways") {

    ui::Document doc(400, 300);
    auto& box = doc.add<ui::Element>();
    box.setStyle("position: absolute; left: 0; top: 0; width: 200px; height: 100px; padding: 10px; overflow-x: auto");
    auto& head = box.add<ui::Element>();
    head.setStyle("position: sticky; top: 0; height: 20px; width: 500px; flex-shrink: 0; z-index: 1; background: red");
    auto& wide = box.add<ui::Element>();
    wide.setStyle("width: 500px; height: 300px; background: blue");
    settle(doc);
    const float left = wide.bounds().x, top = wide.bounds().y;

    // With Shift, or with a wheel that goes that way; down without.
    doc.pointerMove({100, 60});
    doc.wheel({0, -1}, ui::InputEvent::Shift);
    settle(doc, 60, 0.05f);
    CHECK(wide.bounds().x < left - 20);
    CHECK(wide.bounds().y == Approx(top));
    doc.wheel({100, 0});
    settle(doc, 60, 0.05f);
    CHECK(box.scrollOffsetX() == Approx(0));
    doc.wheel({-100, 0});
    settle(doc, 60, 0.05f);
    CHECK(box.scrollOffsetX() == Approx(320));// to the end: 500 and the padding, less 200
    CHECK(wide.bounds().right() == Approx(190));

    // Down, what is sticky stays at the top, and goes along to the side.
    doc.wheel({0, -1});
    settle(doc, 60, 0.05f);
    CHECK(wide.bounds().y < top - 20);
    CHECK(head.bounds().y == Approx(10));
    CHECK(head.bounds().x == Approx(wide.bounds().x));
    CHECK(doc.elementAt({100, 15}) == &head);

    // Its thumb is dragged.
    doc.pointerMove({180, 95});
    doc.pointerDown(0);
    doc.pointerMove({20, 95});
    doc.pointerUp(0);
    settle(doc);
    CHECK(box.scrollOffsetX() < 20);

    // Into sight, both ways; and when there is room again it goes back.
    box.scrollTo(0);
    auto& far = wide.add<ui::Element>();
    far.setStyle("position: absolute; left: 400px; top: 200px; width: 20px; height: 20px");
    settle(doc);
    far.scrollIntoView();
    settle(doc);
    CHECK(far.bounds().right() <= 190.5f);
    CHECK(far.bounds().bottom() <= 90.5f);
    CHECK(far.bounds().x >= 10);
    box.setStyle("width", "600px");
    settle(doc);
    CHECK(box.scrollOffsetX() == 0);

    // Where nothing goes sideways, Shift does not stop the wheel.
    auto& tall = doc.add<ui::Element>();
    tall.setStyle("position: absolute; left: 0; top: 150px; width: 100px; height: 100px; overflow: auto");
    tall.add<ui::Element>().setStyle("height: 500px; background: green");
    settle(doc);
    doc.pointerMove({50, 200});
    doc.wheel({0, -1}, ui::InputEvent::Shift);
    settle(doc, 60, 0.05f);
    CHECK(tall.scrollOffset() > 20);
}

namespace {

    struct Sensor {
        std::string name;
        double rate;
        std::string state;
    };

    struct Bench {
        ui::Document doc{500, 300};
        std::vector<Sensor> sensors{{"Lidar 10", 20, "ok"}, {"Camera", 30, "late"}, {"lidar 2", 10, "ok"}, {"IMU", 400, "ok"}, {"GPS", std::nan(""), ""}};
        ui::Table& table{doc.add<ui::Table>()};
        std::vector<size_t> told;

        Bench() {
            table.setStyle("position: absolute; left: 0; top: 0; width: 500px; height: 300px");
            table.addColumn("Sensor", [this](size_t i) { return sensors[i].name; });
            table.addColumn("Rate [Hz]", [this](size_t i) { return sensors[i].rate; }, 1);
            table.addColumn("State", [this](size_t i) { return sensors[i].state; }).setClass([this](size_t i) { return sensors[i].state; });
            table.setCount(sensors.size());
            table.onSelect([this](size_t row) { told.push_back(row); });
            settle(doc);
        }
        [[nodiscard]] ui::Element& heading(size_t column) const { return *table.children()[0]->children()[column]; }
        [[nodiscard]] ui::Element& cell(size_t row, size_t column) const {
            REQUIRE(table.row(row));
            return *table.row(row)->children()[column];
        }
        // The first column from top to bottom, as it is shown.
        [[nodiscard]] std::string order() const {
            std::map<float, std::string> at;
            for (size_t i = 0; i < table.count(); ++i) {
                if (const auto* row = table.row(i)) at[row->bounds().y] = sensors[i].name;
            }
            std::string out;
            for (const auto& [y, name] : at) out += (out.empty() ? "" : ", ") + name;
            return out;
        }
    };

}// namespace

TEST_CASE("a table shows a column for each thing there is to say") {

    Bench b;
    CHECK(b.cell(0, 0).text() == "Lidar 10");
    CHECK(b.cell(0, 1).text() == "20.0");
    CHECK(b.cell(4, 1).text().empty());
    CHECK(b.cell(1, 2).hasClass("late"));
    CHECK(b.order() == "Lidar 10, Camera, lidar 2, IMU, GPS");
    // Under their headings, and as wide as the table together.
    for (size_t i = 0; i < 3; ++i) {
        CHECK(b.cell(2, i).bounds().x == Approx(b.heading(i).bounds().x));
        CHECK(b.cell(2, i).bounds().w == Approx(b.heading(i).bounds().w));
    }
    CHECK(b.cell(0, 2).bounds().right() == Approx(500));
    CHECK(b.table.row(0)->bounds().y == Approx(b.heading(0).bounds().bottom() + 1));

    // It is asked every frame, and a change is no new layout.
    b.doc.update(0.f);
    b.sensors[0].rate = 25;
    b.sensors[0].state = "late";
    settle(b.doc, 2);
    CHECK(b.cell(0, 1).text() == "25.0");
    CHECK(b.cell(0, 2).hasClass("late"));
    CHECK_FALSE(b.cell(0, 2).hasClass("ok"));

    b.sensors.push_back({"Sonar", 5, "ok"});
    b.table.setCount(b.sensors.size());
    settle(b.doc);
    CHECK(b.cell(5, 0).text() == "Sonar");
    b.sensors.resize(1);
    b.table.setCount(1);
    settle(b.doc);
    CHECK(b.order() == "Lidar 10");
    b.table.clear();
    settle(b.doc);
    CHECK(b.table.count() == 0);
}

TEST_CASE("a press on a heading sorts by it, the other way, and not at all") {

    Bench b;
    click(b.doc, b.heading(0).bounds().center());
    CHECK(b.order() == "Camera, GPS, IMU, lidar 2, Lidar 10");// numbers in a name count as numbers
    CHECK(b.table.sortedBy() == 0u);
    click(b.doc, b.heading(0).bounds().center());
    CHECK(b.order() == "Lidar 10, lidar 2, IMU, GPS, Camera");
    CHECK(b.table.descending());
    click(b.doc, b.heading(0).bounds().center());
    CHECK(b.order() == "Lidar 10, Camera, lidar 2, IMU, GPS");
    CHECK_FALSE(b.table.sortedBy());

    // What has no number is last both ways.
    b.table.sortBy(1);
    settle(b.doc);
    CHECK(b.order() == "lidar 2, Lidar 10, Camera, IMU, GPS");
    b.table.sortBy(1, true);
    settle(b.doc);
    CHECK(b.order() == "IMU, Camera, Lidar 10, lidar 2, GPS");

    // The values change under it: at refresh() the rows do.
    b.sensors[3].rate = 1;
    settle(b.doc);
    CHECK(b.order() == "IMU, Camera, Lidar 10, lidar 2, GPS");
    CHECK(b.cell(3, 1).text() == "1.0");
    b.table.refresh();
    settle(b.doc);
    CHECK(b.order() == "Camera, Lidar 10, lidar 2, IMU, GPS");

    b.table.column(2).setSortable(false);
    settle(b.doc);
    click(b.doc, b.heading(2).bounds().center());
    CHECK(b.table.sortedBy() == 1u);

    b.table.setFilter([&](size_t i) { return b.sensors[i].state == "ok"; });
    settle(b.doc);
    CHECK(b.order() == "Lidar 10, lidar 2, IMU");
    CHECK(b.table.shownCount() == 3);
    CHECK(b.table.count() == 5);
    CHECK_FALSE(b.table.row(1));
    b.table.setFilter({});
    b.table.unsort();
    settle(b.doc);
    CHECK(b.order() == "Lidar 10, Camera, lidar 2, IMU, GPS");
}

TEST_CASE("a column is dragged wider, and the table scrolls sideways") {

    Bench b;
    const float first = b.heading(0).bounds().w, second = b.heading(1).bounds().w;
    const auto edge = [&](size_t i) { return Vector2(b.heading(i).bounds().right() - 3, 14.f); };

    // The first one takes what is left, so it gives way.
    pull(b.doc, edge(1), {{edge(1).x - 30, 14.f}});
    drop(b.doc);
    CHECK(b.heading(1).bounds().w == Approx(second - 30).margin(1));
    CHECK(b.heading(0).bounds().w == Approx(first + 30).margin(1));
    CHECK_FALSE(b.table.sortedBy());// a drag is no press

    // Once it has been dragged itself it stays as it is.
    pull(b.doc, edge(0), {{100.f, 14.f}});
    drop(b.doc);
    CHECK(b.heading(0).bounds().w == Approx(103).margin(1));
    CHECK(b.cell(0, 0).bounds().w == Approx(103).margin(1));
    CHECK(b.table.row(0)->bounds().w == Approx(500));
    pull(b.doc, edge(0), {{-300.f, 14.f}});
    drop(b.doc);
    CHECK(b.heading(0).bounds().w >= 30);

    // Wider than there is room for.
    b.table.column(0).setWidth(450);
    settle(b.doc);
    b.doc.pointerMove({250, 150});
    b.doc.wheel({0, -100}, ui::InputEvent::Shift);
    settle(b.doc, 60, 0.05f);
    CHECK(b.heading(2).bounds().right() == Approx(500));
    CHECK(b.cell(0, 2).bounds().right() == Approx(500));
    CHECK(b.heading(0).bounds().x < -50);
    CHECK(b.heading(0).bounds().y == Approx(0));

    // A double click fits it to what is in it.
    b.table.scrollToX(0);
    b.table.column(0).setWidth(300);
    settle(b.doc);
    b.doc.pointerMove(edge(0));
    for (int i = 0; i < 2; ++i) {
        b.doc.pointerDown(0);
        b.doc.pointerUp(0);
    }
    settle(b.doc);
    CHECK(b.heading(0).bounds().w < 120);
    CHECK(b.heading(0).bounds().w > 50);
    CHECK_FALSE(b.table.sortedBy());
}

TEST_CASE("rows of a table are selected where they are shown") {

    Bench b;
    b.table.sortBy(0);// Camera 1, GPS 4, IMU 3, lidar 2 2, Lidar 10 0
    settle(b.doc);
    click(b.doc, b.cell(3, 1));
    CHECK(b.table.selected() == 3u);
    CHECK(b.told == std::vector<size_t>{3});
    CHECK(b.table.row(3)->hasClass("ui-selected"));
    press(b.doc, Key::DOWN);
    CHECK(b.table.selected() == 2u);
    press(b.doc, Key::HOME);
    CHECK(b.table.selected() == 1u);
    press(b.doc, Key::END);
    CHECK(b.table.selected() == 0u);
    press(b.doc, Key::DOWN);
    CHECK(b.table.selected() == 0u);

    // The row stays the one it is when the order changes.
    b.table.sortBy(1);
    settle(b.doc);
    CHECK(b.table.selected() == 0u);
    CHECK(b.table.row(0)->hasClass("ui-selected"));

    // Several.
    b.table.sortBy(0);
    b.table.setMultiple(true);
    settle(b.doc);
    click(b.doc, b.cell(4, 0));
    click(b.doc, b.cell(2, 0).bounds().center(), 0, ui::InputEvent::Shift);
    CHECK(b.table.selection() == std::vector<size_t>{4, 3, 2});
    CHECK(b.table.selectedText() == "GPS\t\t\nIMU\t400.0\tok\nlidar 2\t10.0\tok\n");
    click(b.doc, b.cell(3, 0).bounds().center(), 0, ui::InputEvent::Control);
    CHECK(b.table.selection() == std::vector<size_t>{4, 2});
    press(b.doc, Key::A, ui::InputEvent::Control);
    CHECK(b.table.selection().size() == 5);
    b.told.clear();
    b.table.setSelected(1);
    CHECK(b.told.empty());
    b.sensors.resize(1);
    b.table.setCount(1);
    CHECK_FALSE(b.table.selected());

    size_t opened = 99;
    b.table.onActivate([&](size_t row) { opened = row; });
    click(b.doc, b.cell(0, 0));
    press(b.doc, Key::ENTER);
    CHECK(opened == 0);
}

TEST_CASE("a table of very many rows makes those that are seen") {

    ui::Document doc(400, 300);
    auto& table = doc.add<ui::Table>();
    table.setStyle("position: absolute; left: 0; top: 0; width: 400px; height: 300px");
    size_t asked = 0;
    int buttons = 0;
    table.addColumn("Row", [&](size_t i) { ++asked; return static_cast<double>(i); }, 0);
    table.addColumn("", [](size_t) { return ""; }).setContent([&](size_t row, ui::Element& cell) {
        ++buttons;
        cell.add<ui::Button>("Open " + std::to_string(row));
    });
    table.setCount(1'000'000);
    settle(doc);
    CHECK(asked < 1000);
    CHECK(buttons < 40);
    table.scrollToRow(500'000);
    settle(doc);
    REQUIRE(table.row(500'000));
    const ui::Rect at = table.row(500'000)->bounds();
    CHECK(at.y >= 28);// not under the headings
    CHECK(at.bottom() <= 300.5f);
    CHECK(table.row(500'000)->children()[1]->children()[0]->text() == "Open 500000");
    table.scrollToRow(0);
    settle(doc);
    CHECK(table.row(0)->bounds().y == Approx(28));
    table.scrollToRow(999'999);
    settle(doc);
    CHECK(table.row(999'999)->bounds().bottom() <= 300.5f);

    // A column that comes later, and all others gone.
    table.addColumn("Twice", [](size_t i) { return 2.0 * static_cast<double>(i); }, 0);
    settle(doc);
    CHECK(table.row(999'999)->children()[2]->text() == "1999998");
    table.sortBy(2);
    table.clearColumns();
    settle(doc);
    CHECK(table.columnCount() == 0);
}

// ---- File dialog ---------------------------------------------------------------------------

namespace {

    // A folder of its own in the temporary one, gone again at the end.
    struct Files {
        std::filesystem::path root;

        Files() {
            root = std::filesystem::temp_directory_path() / ("threepp_file_dialog_" + std::to_string(std::random_device{}()));
            std::filesystem::create_directories(root / "models");
            std::filesystem::create_directories(root / "textures");
            std::filesystem::create_directories(root / ".git");
            for (const auto& name : {"scene 2.json", "scene 10.json", "notes.txt", ".hidden.json"}) write(root / name);
            write(root / std::filesystem::path(u8"sm\u00f8rbr\u00f8d.json"));
            write(root / "models" / "car.json");
        }

        ~Files() {
            std::error_code ignored;
            std::filesystem::remove_all(root, ignored);
        }

        static void write(const std::filesystem::path& file) { std::ofstream(file) << "{}"; }
    };

    std::vector<std::string> names(const std::vector<ui::FileDialog::Entry>& entries) {
        std::vector<std::string> out;
        for (const auto& e : entries) out.push_back(ui::FileDialog::utf8(e.name));
        return out;
    }

    void doubleClick(ui::Document& doc, const ui::Element& element) {
        doc.pointerMove(element.bounds().center());
        for (int i = 0; i < 2; ++i) {
            doc.pointerDown();
            doc.pointerUp();
        }
        settle(doc);
    }

    template<class T>
    T* firstOf(ui::Element& in) {
        if (auto* found = dynamic_cast<T*>(&in)) return found;
        for (const auto& c : in.children()) {
            if (auto* found = firstOf<T>(*c)) return found;
        }
        return nullptr;
    }

}// namespace

TEST_CASE("a folder is listed with its folders first, then the files of the kind asked for, in the order of their names") {

    const Files files;
    const std::string smor = ui::FileDialog::utf8(std::filesystem::path(u8"sm\u00f8rbr\u00f8d.json"));
    std::error_code error;
    CHECK(names(ui::FileDialog::list(files.root, {".json"}, false, error)) ==
          std::vector<std::string>{"models", "textures", "scene 2.json", "scene 10.json", smor});
    CHECK_FALSE(error);
    CHECK(names(ui::FileDialog::list(files.root, {}, true, error)) ==
          std::vector<std::string>{".git", "models", "textures", ".hidden.json", "notes.txt", "scene 2.json", "scene 10.json", smor});
    CHECK(ui::FileDialog::fromUtf8(smor) == std::filesystem::path(u8"sm\u00f8rbr\u00f8d.json"));

    CHECK(ui::FileDialog::list(files.root / "not here", {}, false, error).empty());
    CHECK(error);
}

TEST_CASE("a file dialog goes into a folder and back, and opens a file chosen or named") {

    const Files files;
    ui::Document doc(1000, 700);
    std::filesystem::path got;
    auto& dialog = ui::FileDialog::open(doc, "Open", {.folder = files.root, .extensions = {".json"}},
                                        [&](const std::filesystem::path& file) { got = file; });
    settle(doc);
    CHECK(std::filesystem::equivalent(dialog.folder(), files.root));
    REQUIRE(dialog.entries().size() == 5);

    // A double click goes into a folder; Backspace comes back to it, chosen.
    REQUIRE(dialog.table().row(0));
    doubleClick(doc, *dialog.table().row(0));
    CHECK(dialog.folder().filename() == "models");
    CHECK(names(dialog.entries()) == std::vector<std::string>{"car.json"});
    press(doc, Key::BACKSPACE);
    CHECK(std::filesystem::equivalent(dialog.folder(), files.root));
    CHECK(dialog.table().selected() == std::optional<size_t>{0});

    // The folders of the path are buttons to go back to.
    doubleClick(doc, *dialog.table().row(1));
    CHECK(dialog.folder().filename() == "textures");
    ui::Element* back = nullptr;
    for (const auto& c : dialog.body().children()[0]->children()) {// the path
        if (c->text() == ui::FileDialog::utf8(files.root.filename())) back = c.get();
    }
    REQUIRE(back);
    click(doc, *back);
    CHECK(std::filesystem::equivalent(dialog.folder(), files.root));

    // A file chosen goes into the name, and a name without its extension is found.
    click(doc, *dialog.table().row(3));
    CHECK(dialog.nameField().text() == "scene 10.json");
    click(doc, dialog.nameField());
    press(doc, Key::A, ui::InputEvent::Control);
    type(doc, "scene 2");
    press(doc, Key::ENTER);
    CHECK(got.filename() == "scene 2.json");
    CHECK(std::filesystem::equivalent(got.parent_path(), files.root));
    CHECK(doc.dialog() == nullptr);

    // The next one begins where this one was left.
    auto& next = ui::FileDialog::open(doc, "Open", {}, {});
    CHECK(std::filesystem::equivalent(next.folder(), files.root));
    next.close();
}

TEST_CASE("a file dialog saves with the extension, and asks before it replaces a file") {

    const Files files;
    ui::Document doc(1000, 700);
    std::filesystem::path got;
    const auto chosen = [&](const std::filesystem::path& file) { got = file; };
    const ui::FileDialog::Options options{.mode = ui::FileDialog::Mode::Save, .folder = files.root, .extensions = {"JSON"}, .name = "new"};

    ui::FileDialog::open(doc, "Save", options, chosen);
    settle(doc);
    click(doc, *firstOf<ui::TextField>(*doc.dialog()));
    press(doc, Key::ENTER);
    CHECK(got.filename() == "new.json");
    CHECK(doc.dialog() == nullptr);

    got.clear();
    auto& dialog = ui::FileDialog::open(doc, "Save", options, chosen);
    settle(doc);
    click(doc, dialog.nameField());
    press(doc, Key::A, ui::InputEvent::Control);
    type(doc, "scene 2");
    press(doc, Key::ENTER);
    // Another dialog asks; Escape leaves the first one as it was.
    REQUIRE(doc.dialog());
    CHECK(doc.dialog() != &dialog);
    CHECK(got.empty());
    press(doc, Key::ESCAPE);
    CHECK(doc.dialog() == &dialog);
    click(doc, dialog.nameField());
    press(doc, Key::ENTER);
    REQUIRE(doc.dialog() != &dialog);
    press(doc, Key::ENTER);// Replace
    CHECK(got.filename() == "scene 2.json");
    CHECK(doc.dialog() == nullptr);
}

TEST_CASE("a file dialog shows every file when asked, and says when a folder cannot be read") {

    const Files files;
    ui::Document doc(1000, 700);
    auto& dialog = ui::FileDialog::open(doc, "Open", {.folder = files.root, .extensions = {".json"}}, {});
    settle(doc);
    CHECK(dialog.entries().size() == 5);
    auto* filter = firstOf<ui::Select>(*dialog.body().children()[3]);// beside the name
    REQUIRE(filter);
    click(doc, *filter);
    click(doc, item(doc, "All files"));
    CHECK(dialog.entries().size() == 6);

    dialog.show(files.root / "not here");
    settle(doc);
    CHECK(dialog.entries().empty());
    const auto* note = dynamic_cast<ui::Label*>(dialog.body().children()[2].get());
    REQUIRE(note);
    CHECK(note->visible());
    CHECK(note->text().find("cannot be read") != std::string::npos);
}

// ---- What ImGui did with its format strings and its capture ---------------------------------

TEST_CASE("a key held is not the program's while a field has the keyboard, and comes back after") {

    Window window;
    ui::Document doc(window);
    auto& panel = doc.add<ui::Panel>("Panel");
    std::string name;
    auto& field = panel.textField("Name", name);
    int mods = -1;
    panel.on(ui::InputEvent::Type::PointerDown, [&](ui::InputEvent& e) { mods = e.mods; });
    settle(doc);

    window.press(Key::W);
    CHECK(window.isKeyDown(Key::W));
    field.focus();
    REQUIRE(doc.wantsKeyboard());
    CHECK_FALSE(window.isKeyDown(Key::W));
    CHECK(window.isKeyHeld(Key::W));

    // The interface itself still knows what is held: Shift with a press.
    window.press(Key::LEFT_SHIFT);
    const auto at = panel.title().bounds().center();
    window.move(at.x, at.y);
    window.down(at.x, at.y);
    window.up(at.x, at.y);
    CHECK((mods & ui::InputEvent::Shift) != 0);
    window.release(Key::LEFT_SHIFT);

    // Never stuck: the keyboard back, the key that is still held is down again.
    doc.focus(nullptr);
    CHECK_FALSE(doc.wantsKeyboard());
    CHECK(window.isKeyDown(Key::W));
    window.release(Key::W);
    CHECK_FALSE(window.isKeyDown(Key::W));
}

TEST_CASE("a text that is cut short shows all of itself when the pointer rests on it") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>("Panel");
    float a = 1.f, b = 2.f;
    const std::string longName = "A name far too long for its column";
    auto& cut = panel.slider(longName, a, 0.f, 10.f);
    auto& whole = panel.slider("Short", b, 0.f, 10.f);
    settle(doc);
    const auto& cutName = *cut.parent()->parent()->children()[0];
    const auto& wholeName = *whole.parent()->parent()->children()[0];
    CHECK(cutName.cut());
    CHECK_FALSE(wholeName.cut());

    const auto tooltip = [&]() -> std::string {
        for (const auto& c : doc.root().children()) {
            if (c->type() == "tooltip") return c->text();
        }
        return {};
    };
    doc.pointerMove(cutName.bounds().center());
    doc.update(0.3f);
    CHECK(tooltip().empty());// not before it has rested
    doc.update(0.3f);
    CHECK(tooltip() == longName);

    doc.pointerMove(wholeName.bounds().center());
    doc.update(1.f);
    CHECK(tooltip().empty());
}

TEST_CASE("the number of a slider reads as it is formatted, and is a number to type in") {

    CHECK(ui::format(3.14159, "%.2f rad") == "3.14 rad");
    CHECK(ui::format(1.5, "%+.1f V") == "+1.5 V");
    CHECK(ui::format(-1.5, "%+.1f V") == "-1.5 V");
    CHECK(ui::format(42.4, "%d%%") == "42%");
    CHECK(ui::format(2.0, "x%g") == "x2");
    CHECK(ui::format(5.0, "%s and 100%%") == "%s and 100%");

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float speed = 7.f;
    int level = 0;
    auto& slider = panel.slider("Speed", speed, 0.f, 20.f).setFormat("%.1f m/s");
    auto& hold = panel.slider("Hold level", level, 0, 3).setFormat([](double v) { return v == 0.0 ? std::string("by distance") : ui::format(v, 0); });
    settle(doc);
    auto& number = dynamic_cast<ui::NumberField&>(*slider.parent()->children()[1]);
    const auto& holdNumber = *hold.parent()->children()[1];
    CHECK(number.text() == "7.0 m/s");
    CHECK(holdNumber.text() == "by distance");
    CHECK(number.bounds().w > 58.f);// room for the unit
    CHECK(number.bounds().right() <= panel.bounds().right());

    // Typed in, it is the number alone, and what is typed with its unit after it is read.
    click(doc, number);
    CHECK(number.text() == "7.00");
    press(doc, Key::A, ui::InputEvent::Control);
    type(doc, "2.5 m/s");
    press(doc, Key::ENTER);
    CHECK(speed == 2.5f);
    doc.focus(nullptr);
    settle(doc);
    CHECK(number.text() == "2.5 m/s");

    level = 2;
    settle(doc);
    CHECK(holdNumber.text() == "2");
}

TEST_CASE("a progress bar with words on it is tall enough for them") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>();
    float u = 0.5f;
    auto bar = std::make_shared<ui::Progress>();
    bar->bind([&] { return u; }).bindText([&] { return ui::format(u * 10.0, "%+.1f V"); });
    panel.row("Voltage", bar);
    auto plain = std::make_shared<ui::Progress>(0.3f);
    panel.row("Plain", plain);
    settle(doc);

    CHECK(bar->text() == "+5.0 V");
    const auto& words = *bar->children()[1];
    CHECK(words.visible());
    CHECK(words.text() == "+5.0 V");
    CHECK(bar->bounds().h >= 18.f);
    CHECK(words.bounds().center().x == Approx(bar->bounds().center().x).margin(1));
    CHECK(plain->bounds().h == Approx(6.f));

    u = 0.2f;
    settle(doc);
    CHECK(words.text() == "+2.0 V");
}
