
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/controls/OrbitControls.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/ui.hpp"

#include <clocale>
#include <cmath>

using namespace threepp;
using Catch::Approx;

namespace {

    void checkBox(const ui::Element& e, float x, float y, float w, float h) {
        const auto b = e.bounds();
        CAPTURE(b.x, b.y, b.w, b.h);
        CHECK(b.x == Approx(x).margin(0.02));
        CHECK(b.y == Approx(y).margin(0.02));
        CHECK(b.w == Approx(w).margin(0.02));
        CHECK(b.h == Approx(h).margin(0.02));
    }

    // An element without the default look, sized by its style alone.
    ui::Element& box(ui::Element& parent, const char* style) {
        auto& e = parent.add<ui::Element>("box");
        e.setStyle(style);
        return e;
    }

    void click(ui::Document& ui, const Vector2& at) {
        ui.pointerMove(at);
        ui.pointerDown();
        ui.pointerUp();
    }

    struct Pixel {
        int r, g, b, a;
    };

    struct Picture {
        int w, h;
        std::vector<unsigned char> rgba;

        explicit Picture(ui::Document& doc)
            : w(static_cast<int>(doc.size().w)), h(static_cast<int>(doc.size().h)) {
            doc.update(0.f).rasterize(rgba, w, h);
        }
        [[nodiscard]] Pixel at(int x, int y) const {
            const auto* p = &rgba[(y * w + x) * 4];
            return {p[0], p[1], p[2], p[3]};
        }
    };

}// namespace

// ---- Layout --------------------------------------------------------------------------

TEST_CASE("a block stacks its children and stretches them") {

    ui::Document doc(400, 300);
    auto& a = box(doc.root(), "height: 40px");
    auto& b = box(doc.root(), "height: 50px; margin: 10px 20px");
    auto& c = box(doc.root(), "height: 25%; width: 50%");
    doc.update(0.f);

    checkBox(a, 0, 0, 400, 40);
    checkBox(b, 20, 50, 360, 50);
    checkBox(c, 0, 110, 200, 75);
}

TEST_CASE("flex items share the line by grow and shrink") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; gap: 10px; padding: 5px; height: 60px");

    SECTION("grow") {
        auto& a = box(row, "width: 50px");
        auto& b = box(row, "flex: 1");
        auto& c = box(row, "flex: 2");
        doc.update(0.f);
        checkBox(a, 5, 5, 50, 50);
        checkBox(b, 65, 5, 320.f / 3.f, 50);
        checkBox(c, 65 + 320.f / 3.f + 10, 5, 640.f / 3.f, 50);
    }
    SECTION("a maximum hands its share on") {
        auto& a = box(row, "flex: 1; max-width: 60px");
        auto& b = box(row, "flex: 1");
        doc.update(0.f);
        checkBox(a, 5, 5, 60, 50);
        checkBox(b, 75, 5, 320, 50);
    }
    SECTION("shrink, in proportion to the size") {
        auto& a = box(row, "width: 300px");
        auto& b = box(row, "width: 300px; flex-shrink: 3");
        doc.update(0.f);
        // 610 in 390: 220 too many, shared 1 to 3.
        CHECK(a.bounds().w == Approx(245));
        CHECK(b.bounds().w == Approx(135));
    }
    SECTION("text does not shrink below its longest word") {
        auto& label = row.add<ui::Label>("incomprehensibilities of it");
        auto& b = box(row, "width: 390px");
        doc.update(0.f);
        CHECK(label.bounds().w == Approx(ui::widestWord("incomprehensibilities", doc.face("", false), 14, 0)).margin(0.1));
        CHECK(b.bounds().right() == Approx(395));
    }
}

TEST_CASE("a container sized by its content has room for items that share it") {

    ui::Document doc(400, 300);
    auto& column = box(doc.root(), "display: flex; flex-direction: column");
    auto& bar = box(column, "height: 30px");
    auto& page = box(column, "flex: 1; min-height: 0");
    box(page, "height: 80px");
    auto& after = box(doc.root(), "height: 10px");
    doc.update(0.f);
    checkBox(column, 0, 0, 400, 110);
    checkBox(bar, 0, 0, 400, 30);
    checkBox(page, 0, 30, 400, 80);
    checkBox(after, 0, 110, 400, 10);
}

TEST_CASE("justify, align and auto margins") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; height: 100px");

    SECTION("space between, centred across") {
        row.setStyle("justify-content: space-between; align-items: center");
        auto& a = box(row, "width: 50px; height: 20px");
        auto& b = box(row, "width: 50px; height: 40px");
        auto& c = box(row, "width: 50px; height: 60px; align-self: flex-end");
        doc.update(0.f);
        checkBox(a, 0, 40, 50, 20);
        checkBox(b, 175, 30, 50, 40);
        checkBox(c, 350, 40, 50, 60);
    }
    SECTION("an auto margin takes the room") {
        auto& a = box(row, "width: 50px");
        auto& b = box(row, "width: 50px; margin-left: auto");
        doc.update(0.f);
        checkBox(a, 0, 0, 50, 100);
        checkBox(b, 350, 0, 50, 100);
    }
    SECTION("baselines line up") {
        row.setStyle("align-items: baseline");
        auto& big = row.add<ui::Label>("42");
        big.setStyle("font-size: 40px");
        auto& small = row.add<ui::Label>("km/h");
        doc.update(0.f);
        const auto& face = doc.face("", false);
        const auto baseline = [&](const ui::Element& e) {
            const float size = e.style().layout.fontSize;
            return e.bounds().y + (e.bounds().h - face.ascent(size) - face.descent(size)) * 0.5f + face.ascent(size);
        };
        CHECK(baseline(big) == Approx(baseline(small)).margin(0.05));
    }
}

TEST_CASE("wrapping fills line after line") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; flex-wrap: wrap; gap: 10px; width: 250px");
    std::vector<ui::Element*> items;
    for (int i = 0; i < 5; ++i) items.push_back(&box(row, "width: 100px; height: 30px"));
    doc.update(0.f);
    checkBox(*items[0], 0, 0, 100, 30);
    checkBox(*items[1], 110, 0, 100, 30);
    checkBox(*items[2], 0, 40, 100, 30);
    checkBox(*items[4], 0, 80, 100, 30);
    checkBox(row, 0, 0, 250, 110);
}

TEST_CASE("lines of a wrapped row share the height it has") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; flex-wrap: wrap; align-items: center; width: 100px; height: 100px");
    auto& a = box(row, "width: 60px; height: 20px");
    doc.update(0.f);
    checkBox(a, 0, 40, 60, 20);

    auto& b = box(row, "width: 60px; align-self: stretch");
    doc.update(0.f);
    checkBox(a, 0, 20, 60, 20);// lines of 60 and 40: what one is taller by stays
    checkBox(b, 0, 60, 60, 40);
}

TEST_CASE("in reverse a line begins at the far end") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; flex-direction: row-reverse; gap: 10px; width: 300px; height: 40px");
    auto& a = box(row, "width: 50px; margin-right: 5px");
    auto& b = box(row, "width: 60px");
    doc.update(0.f);
    checkBox(a, 245, 0, 50, 40);
    checkBox(b, 175, 0, 60, 40);
    row.setStyle("justify-content: flex-end");
    doc.update(0.f);
    checkBox(b, 0, 0, 60, 40);
    row.setStyle("justify-content: flex-start");
    b.setStyle("margin-right: auto");
    doc.update(0.f);
    checkBox(b, 0, 0, 60, 40);

    // What is taller than a column that scrolls can all be scrolled to.
    auto& column = box(doc.root(), "display: flex; flex-direction: column-reverse; height: 100px; overflow: auto");
    auto& first = box(column, "height: 80px");
    auto& last = box(column, "height: 80px");
    doc.update(0.f);
    checkBox(last, 0, 40, 400, 80);
    column.scrollTo(60.f);
    doc.update(0.f);
    checkBox(first, 0, 60, 400, 80);
}

TEST_CASE("auto margins centre what a max-width limits") {

    ui::Document doc(1000, 300);
    auto& page = box(doc.root(), "max-width: 600px; margin: 0 auto");
    auto& text = page.add<ui::Label>("Hello");
    auto& button = box(doc.root(), "margin: 0 auto; height: 10px");
    box(button, "width: 70px");
    doc.update(0.f);
    CHECK(page.bounds().x == 200.f);
    CHECK(page.bounds().w == 600.f);
    CHECK(text.bounds().w == 600.f);
    CHECK(button.bounds().w == 70.f);// without one it has the size of its content
    doc.setSize(500, 300);
    doc.update(0.f);
    CHECK(page.bounds().w == 500.f);
}

TEST_CASE("padding in percent is there for an item of a row") {

    ui::Document doc(300, 300);
    auto& main = box(doc.root(), "display: flex; flex: 1; min-height: 0");
    auto& inside = box(box(main, "flex: 1; padding: 10%"), "height: 10px");
    doc.update(0.f);
    checkBox(inside, 30, 30, 240, 10);
}

TEST_CASE("a grid has fixed, content and shared columns") {

    ui::Document doc(400, 300);
    auto& grid = box(doc.root(), "display: grid; grid-template-columns: auto 100px repeat(2, 1fr); gap: 4px 8px");
    auto& a = box(grid, "width: 40px; height: 10px");
    auto& b = box(grid, "height: 30px");
    auto& c = box(grid, "");
    auto& d = box(grid, "");
    auto& wide = box(grid, "grid-column: span 3; height: 20px");
    doc.update(0.f);
    const float share = (400.f - 40.f - 100.f - 24.f) / 2.f;
    checkBox(a, 0, 0, 40, 10);
    checkBox(b, 48, 0, 100, 30);
    checkBox(c, 156, 0, share, 30);
    checkBox(d, 164 + share, 0, share, 30);
    checkBox(wide, 0, 34, 156 + share, 20);
}

TEST_CASE("absolute children are placed in their parent") {

    ui::Document doc(400, 300);
    auto& frame = box(doc.root(), "margin: 10px; height: 200px; border: 2px solid red");
    auto& corner = box(frame, "position: absolute; right: 5px; bottom: 6px; width: 50px; height: 20px");
    auto& filled = box(frame, "position: absolute; inset: 10px 20px");
    auto& centred = box(frame, "position: absolute; inset: 0; margin: auto; width: 100px; height: 40px");
    doc.update(0.f);
    checkBox(corner, 10 + 380 - 2 - 5 - 50, 10 + 200 - 2 - 6 - 20, 50, 20);
    checkBox(filled, 32, 22, 336, 176);
    checkBox(centred, 150, 90, 100, 40);
}

TEST_CASE("a window resize lays out again") {

    ui::Document doc(400, 300);
    auto& a = box(doc.root(), "width: 50%; height: 10vh");
    doc.update(0.f);
    checkBox(a, 0, 0, 200, 30);
    doc.setSize(1600, 1000, 2.f);
    doc.update(0.f);
    checkBox(a, 0, 0, 400, 50);
}

TEST_CASE("an element at rest costs nothing") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>("Panel");
    float v = 3.f;
    panel.slider("Speed", v, 0.f, 10.f);
    const auto version = doc.update(0.01f).version;
    for (int i = 0; i < 10; ++i) CHECK(doc.update(0.01f).version == version);
    v = 4.f;
    CHECK(doc.update(0.01f).version != version);
}

// ---- Text ----------------------------------------------------------------------------

TEST_CASE("text wraps at spaces and at line breaks") {

    const auto face = ui::FontFace::defaultRegular();
    const std::string text = "the quick brown fox\njumps";
    const float width = std::max(face->width("the quick", 14), face->width("brown fox", 14)) + 0.1f;
    const auto lines = ui::breakLines(text, *face, 14, 0, width);
    REQUIRE(lines.size() == 3);
    CHECK(text.substr(lines[0].begin, lines[0].end - lines[0].begin) == "the quick");
    CHECK(text.substr(lines[1].begin, lines[1].end - lines[1].begin) == "brown fox");
    CHECK(text.substr(lines[2].begin, lines[2].end - lines[2].begin) == "jumps");
}

TEST_CASE("a tab is a space, and the rest of a Windows line break is nothing") {

    const auto& face = *ui::FontFace::defaultRegular();
    CHECK(face.width("a\tb", 20) == Approx(face.width("a b", 20)));
    CHECK(face.width("ab\r", 20) == Approx(face.width("ab", 20)));
    CHECK(face.outline(U'\r').contours.empty());
    const auto lines = ui::breakLines("aaa\tbbb", face, 20, 0, face.width("aaa ", 20));
    REQUIRE(lines.size() == 2);
    CHECK(lines[0].end == 3);
    CHECK(lines[1].begin == 4);
}

TEST_CASE("malformed UTF-8 neither hangs nor reads past the end") {

    for (const std::string bad : {"\xC3", "a\xE2\x82", "\xFF\xFE", "\xF0\x9F\x98", "\x80\x80"}) {
        size_t pos = 0;
        int n = 0;
        while (pos < bad.size() && n < 10) {
            ui::nextCodePoint(bad, pos);
            ++n;
        }
        CHECK(pos == bad.size());
    }
}

TEST_CASE("glyphs cover the area of their strokes, once where they overlap") {

    const auto face = ui::FontFace::defaultBold();
    ui::GlyphAtlas atlas;
    const auto covered = [&](char32_t c) {
        const auto g = atlas.glyph(*face, c, 100.f, 0);
        double sum = 0;
        for (int y = 0; y < g.h; ++y) {
            for (int x = 0; x < g.w; ++x) sum += atlas.pixels()[(g.y + y) * atlas.width() + g.x + x] / 255.0;
        }
        return sum;
    };
    // Roboto Bold's outlines, in units of 1/2048 em: l is a bar, H two stems
    // and a crossbar that runs into both of them.
    const double unit = 100.0 / 2048.0;
    CHECK(covered(U'l') == Approx(289 * 1536 * unit * unit).epsilon(0.005));
    CHECK(covered(U'H') == Approx((599 * 1456 + 586 * 234) * unit * unit).epsilon(0.005));
}

TEST_CASE("an atlas that fills up starts over and the list is painted again") {

    ui::Document doc(900, 900);
    auto& label = doc.add<ui::Label>("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789");
    for (int size = 100; size < 200; size += 3) {
        label.setStyle("font-size", std::to_string(size) + "px");
        const auto& list = doc.update(0.f);
        for (const auto& p : list.primitives) {
            if (static_cast<int>(p.params[0]) == ui::Primitive::Glyph) REQUIRE(p.uv[1] + p.rect[3] <= static_cast<float>(list.atlas->height()));
        }
    }
    CHECK(doc.update(0.f).atlas->height() <= 4096);
}

// ---- Style ---------------------------------------------------------------------------

TEST_CASE("colours are read as CSS writes them") {

    CHECK(ui::Rgba::parse("#f80")->packed() == ui::Rgba::hex(0xff8800).packed());
    CHECK(ui::Rgba::parse("#ff880080")->packed() >> 24 == 0x80);
    CHECK(ui::Rgba::parse("rgb(255, 136, 0)")->packed() == ui::Rgba::hex(0xff8800).packed());
    CHECK(ui::Rgba::parse("rgba(0 0 0 / 50%)")->a == Approx(0.5f));
    CHECK(ui::Rgba::parse("hsl(120, 100%, 50%)")->packed() == ui::Rgba::hex(0x00ff00).packed());
    CHECK(ui::Rgba::parse("Tomato")->packed() == ui::Rgba::hex(0xff6347).packed());
    CHECK(ui::Rgba::parse("DarkBlue") == ui::Rgba::hex(0x00008b));
    CHECK(ui::Rgba::parse("rebeccapurple") == ui::Rgba::hex(0x663399));
    CHECK_FALSE(ui::Rgba::parse("#12345"));
    CHECK_FALSE(ui::Rgba::parse("no such colour"));
    // What a stylesheet names is what shows, and a scene colour comes back.
    const Color c(0x336699);
    CHECK(ui::Rgba::fromColor(c).packed() == ui::Rgba::hex(0x336699).packed());
    CHECK(ui::Rgba::hex(0x336699).toColor().r == Approx(c.r).margin(1e-4));
}

TEST_CASE("rules win by specificity, then by order, and inline over all") {

    ui::Document doc(400, 300);
    doc.addStyleSheet(R"(
        #one { width: 10px }
        .a.b { width: 20px }
        .a { width: 30px; height: 5px }
        .b { height: 6px }
        box > label { color: #ff0000 }
        box box label { color: #00ff00 }
        label:hover { color: #0000ff }
    )");
    auto& one = box(doc.root(), "");
    one.setId("one").addClass("a b");
    auto& two = box(doc.root(), "");
    two.addClass("a b");
    auto& label = two.add<ui::Label>("x");
    auto& inner = box(two, "").add<ui::Label>("y");
    doc.update(0.f);

    CHECK(one.bounds().w == 10.f);
    CHECK(two.bounds().w == 20.f);
    CHECK(two.style().layout.height == ui::Length(6.f));
    CHECK(label.style().looks.color == ui::Rgba(1, 0, 0));
    CHECK(inner.style().looks.color == ui::Rgba(0, 1, 0));

    two.setStyle("width: 50px");
    doc.update(0.f);
    CHECK(two.bounds().w == 50.f);
    two.setStyle("width", "");
    two.removeClass("b");
    doc.update(0.f);
    CHECK(two.bounds().w == 30.f);
}

TEST_CASE("a style that is set again counts again") {

    ui::Document doc(100, 100);
    auto& a = box(doc.root(), "background: #ff0000; position: absolute; left: 30px");
    a.setStyle("background-color: #0000ff; inset: 5px");
    a.setStyle("background: #ff0000");
    a.setStyle("left: 30px");
    doc.update(0.f);
    CHECK(a.style().looks.background == ui::Rgba(1, 0, 0));
    CHECK(a.bounds().x == 30.f);
}

TEST_CASE("em, currentColor and line heights do not depend on the order") {

    ui::Document doc(400, 300);
    auto& a = box(doc.root(), "line-height: 40px; letter-spacing: 0.5em; border: 1px solid currentColor; font-size: 28px; color: #00ff00");
    auto& small = a.add<ui::Label>("x");
    small.setStyle("font-size: 14px");
    doc.update(0.f);
    CHECK(a.style().layout.lineHeight * 28.f == Approx(40));
    CHECK(a.style().layout.letterSpacing == 14.f);
    CHECK(a.style().looks.borderColor == ui::Rgba(0, 1, 0));
    CHECK(small.bounds().h == Approx(40));// inherited in pixels
    a.setStyle("line-height: 2");
    doc.update(0.f);
    CHECK(small.bounds().h == Approx(28));// and as a multiple
}

TEST_CASE("each side of a border has its colour") {

    ui::Document doc(100, 100);
    auto& a = box(doc.root(), "width: 50px; height: 50px; border: 2px solid #00ff00; border-left: 4px solid #ff0000; background: black");
    {
        const Picture p(doc);
        CHECK(p.at(1, 25).r == 255);
        CHECK(p.at(25, 1).g == 255);
        CHECK(p.at(49, 25).g == 255);
        CHECK(p.at(25, 49).g == 255);
    }
    a.setStyle("border-color: #0000ff; border-bottom-color: #ff0000; border-top-width: 6px");
    const Picture p(doc);
    CHECK(p.at(1, 25).b == 255);
    CHECK(p.at(25, 5).b == 255);
    CHECK(p.at(25, 49).r == 255);
}

TEST_CASE("units, families and rules that had no effect") {

    ui::Document doc(400, 300);
    auto& a = box(doc.root(), "position: absolute; left: 0; top: 0; width: 10px; height: 10px; translate: 2rem 50vh");
    doc.update(0.f);
    CHECK(a.bounds().x == 28.f);
    CHECK(a.bounds().y == 150.f);
    a.setStyle("translate: 100vw 0");
    doc.update(0.f);
    CHECK(a.bounds().x == 400.f);

    a.setStyle("font-family: \"Not there\", monospace");
    doc.update(0.f);
    CHECK(&doc.face(a.style().layout.fontFamily, false) == ui::FontFace::defaultMono().get());

    doc.addStyleSheet("@import 'x.css'; @media (max-width: 9px) { a { color: red } b { color: red } } .c { height: 33px } @font-face { } .d { width: 44px }");
    auto& b = box(doc.root(), "");
    b.addClass("c d");
    doc.update(0.f);
    CHECK(b.bounds().w == 44.f);
    CHECK(b.bounds().h == 33.f);
}

TEST_CASE("numbers have a point and letters all their bytes, whatever the locale") {

    const std::string before = std::setlocale(LC_ALL, nullptr);
    for (const char* name : {"nb_NO.UTF-8", "de_DE.UTF-8", "de_DE.utf8", "Norwegian_Norway.1252", "German_Germany.1252"}) {
        if (!std::setlocale(LC_ALL, name)) continue;// not on this machine
        ui::Document doc(400, 300);
        doc.load("<p id='p' style='width: 20.5px'>voil\xC3\xA0 tout</p><input id='s' type='range' min='0' max='1' value='0.25'>");
        doc.openMenu([](ui::Menu& m) { m.item("x", [] {}); }, {10.5f, 20.f});
        doc.update(0.f);
        const auto color = ui::Rgba::parse("rgba(24, 26, 30, 0.94)");
        const float width = doc.find("p")->bounds().w, value = doc.find<ui::Slider>("s")->value(), x = doc.popup()->bounds().x;
        const std::string text = doc.find("p")->text();
        std::setlocale(LC_ALL, before.c_str());
        CAPTURE(name);
        CHECK(color->a == Approx(0.94));
        CHECK(width == 20.5f);
        CHECK(value == 0.25f);
        CHECK(x == 10.5f);
        CHECK(text == "voil\xC3\xA0 tout");
    }
    std::setlocale(LC_ALL, before.c_str());
}

TEST_CASE("variables are inherited and may name others") {

    ui::Document doc(400, 300);
    doc.setVariable("--accent", "#102030");
    doc.addStyleSheet(":root { --mark: var(--accent) } .local { --accent: #405060 } i { background: var(--accent); color: var(--nothing, #ffffff) }");
    auto& a = doc.add<ui::Element>("i");
    auto& local = doc.add<ui::Element>();
    local.addClass("local");
    auto& b = local.add<ui::Element>("i");
    doc.update(0.f);
    CHECK(a.style().looks.background.packed() == ui::Rgba::hex(0x102030).packed());
    CHECK(b.style().looks.background.packed() == ui::Rgba::hex(0x405060).packed());
    CHECK(a.style().looks.color == ui::Rgba(1, 1, 1));
    doc.setVariable("--accent", "#aabbcc");
    doc.update(0.f);
    CHECK(a.style().looks.background.packed() == ui::Rgba::hex(0xaabbcc).packed());
}

TEST_CASE("a transition goes from what shows to what is asked") {

    ui::Document doc(100, 100);
    auto& a = box(doc.root(), "width: 100px; height: 100px; background: #000000; transition: 100ms");
    doc.update(0.f);
    a.setStyle("background: #ffffff");
    doc.update(0.f);
    doc.update(0.05f);
    const int half = Picture(doc).at(50, 50).r;
    CHECK(half > 100);
    CHECK(half < 250);
    doc.update(0.1f);
    CHECK(Picture(doc).at(50, 50).r == 255);
    const auto version = doc.update(0.1f).version;
    CHECK(doc.update(0.1f).version == version);
}

// ---- Drawing -------------------------------------------------------------------------

TEST_CASE("a box is sharp, its border inside it, its corners round") {

    ui::Document doc(100, 100);
    box(doc.root(), "position: absolute; left: 10px; top: 10px; width: 60px; height: 40px; background: #ff0000; border: 2px solid #0000ff; border-radius: 10px");
    const Picture p(doc);
    CHECK(p.at(40, 30).r == 255);
    CHECK(p.at(40, 11).b == 255);
    CHECK(p.at(40, 12).r == 255);
    CHECK(p.at(40, 9).a == 0);
    CHECK(p.at(9, 30).a == 0);
    CHECK(p.at(10, 30).a == 255);
    CHECK(p.at(10, 10).a == 0);
    CHECK(p.at(69, 49).a == 0);
}

TEST_CASE("overflow cuts, opacity fades, z-index lifts") {

    ui::Document doc(100, 100);
    auto& frame = box(doc.root(), "position: absolute; left: 0; top: 0; width: 50px; height: 50px; overflow: hidden");
    box(frame, "position: absolute; left: 25px; top: 0; width: 50px; height: 50px; background: #00ff00; opacity: 0.5");
    box(doc.root(), "position: absolute; left: 60px; top: 0; width: 20px; height: 20px; background: #ff0000; z-index: 1");
    box(doc.root(), "position: absolute; left: 60px; top: 0; width: 20px; height: 20px; background: #0000ff");
    const Picture p(doc);
    CHECK(p.at(40, 25).a == 128);
    CHECK(p.at(55, 25).a == 0);
    CHECK(p.at(70, 10).r == 255);
}

TEST_CASE("a clip is no rounder than a pill") {

    ui::Document doc(100, 100);
    auto& frame = box(doc.root(), "width: 80px; height: 40px; overflow: hidden; background: #0000ff");
    box(frame, "height: 40px; background: #ff0000");
    for (const char* radius : {"50%", "999px"}) {
        frame.setStyle("border-radius", radius);
        const Picture p(doc);
        CHECK(p.at(40, 20).r == 255);
        CHECK(p.at(2, 20).r == 255);
        CHECK(p.at(2, 2).a == 0);
    }
}

TEST_CASE("an element's own text is cut and scrolled as children are") {

    ui::Document doc(300, 200);
    const auto inkOutside = [&](int right, int bottom) {
        const Picture p(doc);
        int n = 0;
        for (int y = 0; y < p.h; ++y) {
            for (int x = 0; x < p.w; ++x) n += (x >= right || y >= bottom) && p.at(x, y).a > 0;
        }
        return n;
    };
    auto& line = box(doc.root(), "width: 60px; height: 20px; white-space: nowrap");
    line.setText("A long line of text that goes on");
    CHECK(inkOutside(60, 20) > 0);
    line.setStyle("overflow: hidden");
    CHECK(inkOutside(60, 20) == 0);
    line.remove();

    auto& log = box(doc.root(), "width: 100px; height: 60px; overflow: auto; line-height: 20px");
    log.setText("1\n2\n3\n4\n5\n6\n7\n8");
    CHECK(inkOutside(100, 60) == 0);
    doc.pointerMove({20, 20});
    CHECK(doc.wheel({0, -10}));
    for (int i = 0; i < 100; ++i) doc.update(0.02f);
    CHECK(log.scrollOffset() == Approx(100));// eight lines of 20, of which three are seen
    log.setText("1");
    doc.update(0.f);
    CHECK(log.scrollOffset() == 0.f);
}

TEST_CASE("a shadow lies outside its box") {

    ui::Document doc(100, 100);
    box(doc.root(), "position: absolute; left: 30px; top: 30px; width: 40px; height: 40px; background: rgba(255, 255, 255, 0.5); box-shadow: 0 0 20px #000000");
    const Picture p(doc);
    CHECK(p.at(50, 50).r == 255);
    CHECK(p.at(50, 50).a == 128);
    CHECK(p.at(50, 28).a > 60);
    CHECK(p.at(50, 5).a < 20);
}

TEST_CASE("an image shows the right way up") {

    // Two rows, the first at the bottom: blue under red.
    std::vector<unsigned char> data{0, 0, 255, 255, 0, 0, 255, 255, 255, 0, 0, 255, 255, 0, 0, 255};
    ui::Document doc(40, 40);
    doc.add<ui::ImageView>(Texture::create(Image(data, 2, 2))).setStyle("width: 40px; height: 40px");
    const Picture p(doc);
    CHECK(p.at(20, 2).r == 255);
    CHECK(p.at(20, 37).b == 255);
}

TEST_CASE("an image at its own size looks as one that is resampled") {

    // Every alpha there is, clear and opaque ones among them, over a colour.
    const auto channels = GENERATE(3, 4);
    const int size = 48;
    std::vector<unsigned char> data;
    for (int i = 0; i < size * size; ++i) {
        for (const int c : {i * 7, i * 13, i * 29, i % 5 == 0 ? 0 : i % 5 == 1 ? 255 : i * 11}) {
            if (static_cast<int>(data.size()) < (i + 1) * channels) data.push_back(static_cast<unsigned char>(c % 256));
        }
    }
    const auto texture = Texture::create(Image(data, size, size));
    // The least of a rounded corner has it sampled. Both are cut by the box they are in.
    const auto draw = [&](const std::string& style) {
        ui::Document doc(64, 64);
        auto& frame = box(doc.root(), "position: absolute; left: 9px; top: 6px; width: 30px; height: 40px; overflow: hidden; background: #305070");
        frame.add<ui::ImageView>(texture).setStyle("position: absolute; left: -4px; top: 3px; width: 48px; height: 48px;" + style);
        return Picture(doc);
    };
    const Picture own = draw(""), sampled = draw("border-radius: 0.001px");
    int most = 0;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const auto a = own.at(x, y), b = sampled.at(x, y);
            most = std::max({most, std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b), std::abs(a.a - b.a)});
        }
    }
    CHECK(most <= 1);
}

// ---- Input ---------------------------------------------------------------------------

TEST_CASE("the pointer stops at what can be seen and goes through the rest") {

    ui::Document doc(400, 300);
    auto& layer = box(doc.root(), "position: absolute; inset: 0; padding: 50px");
    auto& panel = box(layer, "width: 100px; height: 100px; background: black");
    doc.update(0.f);
    CHECK(doc.elementAt({10, 10}) == nullptr);
    CHECK(doc.elementAt({60, 60}) == &panel);
    CHECK_FALSE(doc.pointerMove({10, 10}));
    CHECK(doc.pointerMove({60, 60}));
    CHECK(doc.wantsPointer());
    layer.setStyle("pointer-events: none");
    doc.update(0.f);
    CHECK(doc.elementAt({60, 60}) == nullptr);
}

TEST_CASE("a click is a press and a release on the same element") {

    ui::Document doc(400, 300);
    int clicks = 0, around = 0;
    auto& frame = box(doc.root(), "");
    frame.onClick([&] { ++around; });
    auto& a = frame.add<ui::Button>("A", [&] { ++clicks; });
    auto& b = frame.add<ui::Button>("B");
    doc.update(0.f);

    click(doc, a.bounds().center());
    CHECK(clicks == 1);
    CHECK(around == 1);

    doc.pointerMove(a.bounds().center());
    doc.pointerDown();
    CHECK(a.is(ui::Element::Active));
    doc.pointerMove(b.bounds().center());
    doc.pointerUp();
    CHECK(clicks == 1);
    CHECK_FALSE(a.is(ui::Element::Active));

    a.setDisabled(true);
    click(doc, a.bounds().center());
    CHECK(clicks == 1);
}

TEST_CASE("a handler may take its element out of the tree") {

    ui::Document doc(400, 300);
    auto& a = doc.add<ui::Button>("Close me");
    a.onClick([&] { a.remove(); });
    doc.update(0.f);
    click(doc, a.bounds().center());
    CHECK(doc.root().children().empty());
    doc.update(0.f);
    CHECK_FALSE(doc.pointerMove({5, 5}));
}

TEST_CASE("a handler may take away what is to get the focus") {

    ui::Document doc(400, 300);
    auto& frame = box(doc.root(), "");
    const auto fill = [&] {
        frame.clear();
        for (int i = 0; i < 2; ++i) frame.add<ui::TextField>("").setStyle("height: 30px");
        frame.children()[0]->on(ui::InputEvent::Type::Blur, [&](ui::InputEvent&) { frame.clear(); });
        doc.update(0.f);
    };
    fill();
    frame.children()[0]->focus();
    CHECK_NOTHROW(doc.key(Key::TAB, true));
    CHECK(doc.focused() == nullptr);
    CHECK_FALSE(doc.wantsKeyboard());

    fill();
    frame.children()[0]->focus();
    CHECK_NOTHROW(click(doc, {50, 45}));
    CHECK(doc.focused() == nullptr);
}

TEST_CASE("what cannot be seen or used does not keep the keyboard") {

    ui::Document doc(400, 300);
    auto& frame = box(doc.root(), "");
    const auto field = std::make_shared<ui::TextField>("");
    int begun = 0, ended = 0;
    frame.onEdit([&] { ++begun; }, [&] { ++ended; });
    frame.append(field);
    const auto type = [&] {
        doc.update(0.f);
        field->focus();
        doc.text(U'a');
        CHECK(doc.wantsKeyboard());
    };

    type();
    frame.setVisible(false);
    doc.update(0.f);
    CHECK_FALSE(doc.wantsKeyboard());
    CHECK_FALSE(field->is(ui::Element::Focused));
    CHECK(begun == 1);
    CHECK(ended == 1);
    doc.text(U'b');
    CHECK(field->text() == "a");
    frame.setVisible(true);

    type();
    frame.setStyle("display: none");
    doc.update(0.f);
    CHECK_FALSE(doc.wantsKeyboard());
    frame.setStyle("display:");

    type();
    field->setDisabled(true);
    doc.update(0.f);
    CHECK_FALSE(doc.wantsKeyboard());
    CHECK(ended == 3);
    field->setDisabled(false);

    // Out of the tree and in again at once is a move, and it goes on.
    type();
    field->remove();
    frame.append(field);
    doc.update(0.f);
    CHECK(doc.focused() == field.get());
    CHECK(field->is(ui::Element::Focused));
    doc.text(U'c');
    CHECK(field->text().ends_with("ac"));
    field->remove();
    doc.update(0.f);
    CHECK(doc.focused() == nullptr);
    CHECK_FALSE(field->is(ui::Element::Focused));
}

TEST_CASE("a menu or a dialog that was taken out is not open") {

    ui::Document doc(400, 300);
    auto& select = doc.add<ui::Select>(std::vector<std::string>{"A", "B"});
    doc.update(0.f);
    click(doc, select.bounds().center());
    doc.update(0.f);
    REQUIRE(doc.popup());
    select.setVisible(false);
    doc.update(0.f);
    CHECK_FALSE(doc.popup());

    doc.openMenu([](ui::Menu& m) { m.item("x", [] {}); }, {10, 10});
    doc.update(0.f);
    doc.root().clear();
    doc.update(0.f);
    CHECK_FALSE(doc.popup());
    CHECK_FALSE(doc.wantsKeyboard());

    doc.openDialog("One").remove();
    doc.update(0.f);
    CHECK(doc.dialog() == nullptr);
    CHECK(doc.root().children().empty());
}

TEST_CASE("a menu has its width at the edge of the window as well") {

    ui::Document doc(400, 300);
    const auto fill = [](ui::Menu& m) { m.item("An item with a long name", [] {}); };
    doc.openMenu(fill, {20, 20});
    doc.update(0.f);
    const float width = doc.popup()->bounds().w;
    CHECK(doc.popup()->bounds().x == 20.f);
    doc.openMenu(fill, {380, 20});
    doc.update(0.f);
    CHECK(doc.popup()->bounds().w == Approx(width));
    CHECK(doc.popup()->bounds().right() == Approx(400));
}

TEST_CASE("another button meanwhile does not take the click") {

    ui::Document doc(400, 300);
    int clicks = 0;
    auto& a = doc.add<ui::Button>("A", [&] { ++clicks; });
    doc.update(0.f);
    doc.pointerMove(a.bounds().center());
    doc.pointerDown(0);
    doc.pointerDown(1);
    CHECK(doc.pointerUp(0));
    CHECK(clicks == 1);
    CHECK_FALSE(a.is(ui::Element::Active));
    CHECK(doc.pointerUp(1));
    CHECK(clicks == 1);
    CHECK_FALSE(doc.holdsPointer());
}

TEST_CASE("a slider follows the pointer, its variable and the keys") {

    ui::Document doc(400, 300);
    float speed = 2.f, heard = -1.f;
    auto& slider = doc.add<ui::Slider>(0.f, 10.f, 0.f, 0.5f);
    slider.setStyle("width: 214px");// 200 between the ends of the thumb's travel
    slider.bind(speed).onChange([&](float v) { heard = v; });
    doc.update(0.f);
    CHECK(slider.value() == 2.f);
    CHECK(heard == -1.f);

    const float y = slider.bounds().center().y;
    doc.pointerMove({107.f, y});
    doc.pointerDown();
    CHECK(speed == 5.f);
    CHECK(heard == 5.f);
    doc.pointerMove({7 + 151, 290});// the press keeps the pointer
    CHECK(speed == 7.5f);
    doc.pointerMove({1000, 290});
    CHECK(speed == 10.f);
    doc.pointerUp();

    speed = 4.f;
    doc.update(0.f);
    CHECK(slider.value() == 4.f);

    slider.focus();
    CHECK(doc.key(Key::RIGHT, true));
    CHECK(speed == 4.5f);
    CHECK(doc.key(Key::HOME, true));
    CHECK(speed == 0.f);
}

TEST_CASE("the number beside a slider works it, and outlives it") {

    ui::Document doc(400, 300);
    float speed = 2.f;
    auto& panel = doc.add<ui::Panel>("Panel");
    auto& slider = panel.slider("Speed", speed, 0.f, 10.f, 0.5f);
    doc.update(0.f);
    auto* number = dynamic_cast<ui::NumberField*>(slider.parent()->children()[1].get());
    REQUIRE(number);
    CHECK(number->text() == "2.0");
    number->focus();
    number->selectAll();
    for (const char32_t c : std::u32string(U"7.5")) doc.text(c);
    CHECK(speed == 7.5f);
    CHECK(slider.value() == 7.5f);
    slider.remove();
    doc.focus(nullptr);
    doc.update(0.f);
    CHECK(number->value() == 7.5);
}

TEST_CASE("a button last clicked leaves the space bar to the scene") {

    ui::Document doc(400, 300);
    int clicks = 0;
    auto& a = doc.add<ui::Button>("A", [&] { ++clicks; });
    doc.update(0.f);
    click(doc, a.bounds().center());
    CHECK(clicks == 1);
    CHECK_FALSE(doc.key(Key::SPACE, true));
    CHECK(clicks == 1);
    a.focus();// as Tab would
    CHECK(doc.key(Key::SPACE, true));
    CHECK(clicks == 2);
}

TEST_CASE("text is typed, selected, cut and pasted") {

    ui::Document doc(400, 300);
    std::string name = "abc";
    auto& field = doc.add<ui::TextField>();
    field.bind(name);
    doc.update(0.f);
    CHECK_FALSE(doc.wantsKeyboard());
    click(doc, {field.bounds().right() - 3, field.bounds().center().y});
    CHECK(doc.wantsKeyboard());

    CHECK(doc.text(U'\u00e5'));
    CHECK(name == "abc\xC3\xA5");
    doc.key(Key::BACKSPACE, true);
    CHECK(name == "abc");
    doc.key(Key::LEFT, true);
    doc.text(U'-');
    CHECK(name == "ab-c");
    doc.key(Key::HOME, true, ui::InputEvent::Shift);
    doc.key(Key::X, true, ui::InputEvent::Control);
    CHECK(name == "c");
    CHECK(doc.clipboard() == "ab-");
    doc.key(Key::END, true);
    doc.key(Key::V, true, ui::InputEvent::Control);
    CHECK(name == "cab-");
    doc.key(Key::A, true, ui::InputEvent::Control);
    doc.text(U'z');
    CHECK(name == "z");

    // Any key is typing while it has the keyboard, and Escape gives it back.
    CHECK(doc.key(Key::W, true));
    CHECK(doc.key(Key::ESCAPE, true));
    CHECK_FALSE(doc.wantsKeyboard());
    CHECK_FALSE(doc.key(Key::W, true));
}

TEST_CASE("a number field takes what is a number in range") {

    ui::Document doc(400, 300);
    float gain = 1.f;
    auto& field = doc.add<ui::NumberField>(1.0, 0.1);
    field.setRange(0, 5);
    field.bind(gain);
    doc.update(0.f);
    CHECK(field.text() == "1.0");
    field.focus();
    field.selectAll();
    for (const char32_t c : std::u32string(U"2.5")) doc.text(c);
    CHECK(gain == 2.5f);
    doc.text(U'x');
    CHECK(gain == 2.5f);
    CHECK(field.hasClass("ui-invalid"));
    doc.key(Key::ENTER, true);
    CHECK(field.text() == "2.5");
    CHECK(doc.focused() == nullptr);// Enter is the end of it
    field.focus();
    doc.key(Key::UP, true);
    CHECK(gain == Approx(2.6f));
    doc.key(Key::DOWN, true, ui::InputEvent::Shift);
    CHECK(gain == Approx(1.6f));
}

TEST_CASE("a select opens a menu and closes it again") {

    ui::Document doc(400, 300);
    int mode = 0, heard = -1;
    auto& select = doc.add<ui::Select>(std::vector<std::string>{"Idle", "Follow", "Dock"});
    select.bind(mode).onChange([&](int i) { heard = i; });
    doc.update(0.f);

    click(doc, select.bounds().center());
    REQUIRE(doc.popup());
    doc.update(0.f);
    auto* option = doc.popup()->children()[2].get();
    CHECK(option->bounds().y > select.bounds().bottom());
    click(doc, option->bounds().center());
    CHECK(mode == 2);
    CHECK(heard == 2);
    CHECK(select.text() == "Dock");
    CHECK_FALSE(doc.popup());

    click(doc, select.bounds().center());
    doc.update(0.f);
    REQUIRE(doc.popup());
    CHECK(doc.pointerMove({390, 290}) == false);
    CHECK(doc.pointerDown());// outside: closes, and is not for the scene
    doc.pointerUp();
    CHECK_FALSE(doc.popup());

    click(doc, select.bounds().center());
    CHECK(doc.popup());
    doc.update(0.f);
    click(doc, select.bounds().center());// the owner closes it too
    CHECK_FALSE(doc.popup());
    click(doc, select.bounds().center());
    CHECK(doc.key(Key::ESCAPE, true));
    CHECK_FALSE(doc.popup());
    CHECK(mode == 2);
}

TEST_CASE("what is taller than its view is not scrolled while it fills it") {

    ui::Document doc(200, 200);
    auto& view = doc.add<ui::Element>();
    view.setStyle("height: 100px; overflow: auto; display: flex; flex-direction: column");
    view.add<ui::Element>().setStyle("height: 50px; flex-shrink: 0");
    auto& tall = view.add<ui::Element>();
    tall.setStyle("height: 400px; flex-shrink: 0");
    view.add<ui::Element>().setStyle("height: 150px; flex-shrink: 0");
    doc.update(0.f);
    const auto from = [&](float scroll) {
        view.scrollTo(scroll);
        doc.update(0.f);
        tall.scrollIntoView();
        doc.update(0.f);
        return view.scrollOffset();
    };
    CHECK(from(200.f) == 200.f);
    CHECK(from(50.f) == 50.f);
    CHECK(from(0.f) == 50.f);   // its top comes up
    CHECK(from(500.f) == 350.f);// and its end down
}

TEST_CASE("the wheel scrolls what is under it, and the scroll ends at the end") {

    ui::Document doc(400, 300);
    auto& list = box(doc.root(), "height: 100px; overflow: auto; background: black");
    std::vector<ui::Element*> rows;
    for (int i = 0; i < 10; ++i) rows.push_back(&box(list, "height: 30px; flex-shrink: 0"));
    doc.update(0.f);
    checkBox(*rows[9], 0, 270, 400, 30);

    doc.pointerMove({50, 50});
    CHECK(doc.wheel({0, -1}));
    for (int i = 0; i < 100; ++i) doc.update(0.02f);
    CHECK(list.scrollOffset() == 48.f);
    doc.wheel({0, -100});
    for (int i = 0; i < 100; ++i) doc.update(0.02f);
    checkBox(*rows[9], 0, 70, 400, 30);

    for (int i = 0; i < 8; ++i) rows[i]->remove();
    doc.update(0.f);
    CHECK(list.scrollOffset() == 0.f);

    doc.pointerMove({50, 200});
    CHECK_FALSE(doc.wheel({0, -1}));
}

TEST_CASE("the wheel goes on to what is around a list at its end") {

    ui::Document doc(400, 300);
    auto& page = box(doc.root(), "height: 200px; overflow: auto");
    auto& list = box(page, "height: 100px; overflow: auto; background: black");
    box(list, "height: 130px");
    box(page, "height: 400px");
    doc.update(0.f);
    doc.pointerMove({50, 50});
    const auto turn = [&] {
        CHECK(doc.wheel({0, -1}));
        for (int i = 0; i < 100; ++i) doc.update(0.02f);
    };
    turn();
    CHECK(list.scrollOffset() == 30.f);
    CHECK(page.scrollOffset() == 0.f);
    turn();
    CHECK(list.scrollOffset() == 30.f);
    CHECK(page.scrollOffset() == 48.f);
}

TEST_CASE("tab walks the controls in order") {

    ui::Document doc(400, 300);
    auto& a = doc.add<ui::Button>("A");
    auto& b = doc.add<ui::Button>("B");
    auto& hidden = doc.add<ui::Button>("hidden");
    auto& c = doc.add<ui::TextField>("C");
    hidden.setVisible(false);
    doc.update(0.f);
    CHECK_FALSE(doc.key(Key::TAB, true));// nothing has the keyboard: the key is the scene's
    a.focus();
    doc.key(Key::TAB, true);
    CHECK(doc.focused() == &b);
    doc.key(Key::TAB, true);
    CHECK(doc.focused() == &c);
    doc.key(Key::TAB, true);
    CHECK(doc.focused() == &a);
    doc.key(Key::TAB, true, ui::InputEvent::Shift);
    CHECK(doc.focused() == &c);
}

TEST_CASE("tabs, sections and panels fold") {

    ui::Document doc(400, 300);
    auto& tabs = doc.add<ui::Tabs>();
    auto& first = tabs.addPage("One");
    auto& second = tabs.addPage("Two");
    auto& section = first.section("More", false);
    auto& inside = section.label("inside");
    doc.update(0.f);
    CHECK(tabs.selected() == 0);
    CHECK_FALSE(second.visible());

    click(doc, section.children()[0]->bounds().center());
    CHECK(section.isOpen());
    doc.update(0.f);
    CHECK(inside.bounds().h > 0.f);

    click(doc, tabs.children()[0]->children()[1]->bounds().center());
    CHECK(tabs.selected() == 1);
    CHECK(second.visible());
    CHECK_FALSE(first.visible());

    auto& panel = doc.add<ui::Panel>("Title");
    panel.setMovable().setCollapsible();
    panel.label("text");
    doc.update(0.f);
    const auto before = panel.bounds();
    doc.pointerMove({before.x + 60, before.y + 10});// past the arrow
    doc.pointerDown();
    doc.pointerMove({before.x + 110, before.y + 40});
    doc.pointerUp();
    doc.update(0.f);
    CHECK(panel.bounds().x == Approx(before.x + 50).margin(0.01));
    CHECK(panel.bounds().y == Approx(before.y + 30).margin(0.01));
    CHECK(panel.bounds().w == Approx(before.w));
    const Vector2 title{panel.bounds().x + 60, panel.bounds().y + 10};
    doc.update(1.f);
    click(doc, title);
    click(doc, title);
    CHECK(panel.collapsed());
}

// ---- Sizes the user gives ----------------------------------------------------------------

namespace {

    void drag(ui::Document& doc, const Vector2& from, const Vector2& to) {
        doc.pointerMove(from);
        doc.pointerDown();
        doc.pointerMove({(from.x + to.x) * 0.5f, (from.y + to.y) * 0.5f});
        doc.update(0.f);
        doc.pointerMove(to);
        doc.update(0.f);
        doc.pointerUp();
        doc.update(0.f);
    }

}// namespace

TEST_CASE("a divider resizes what does not grow, down to its minimum") {

    ui::Document doc(400, 300);
    auto& row = box(doc.root(), "display: flex; flex: 1");
    auto& side = box(row, "flex: 0 0 100px; min-width: 60px; background: black");
    auto& divider = row.add<ui::Divider>();
    auto& view = box(row, "flex: 1; min-width: 50px");
    int changes = 0;
    divider.onChange([&] { ++changes; });
    doc.update(0.f);
    doc.update(0.f);
    checkBox(side, 0, 0, 100, 300);
    checkBox(view, 101, 0, 299, 300);// the line takes one

    drag(doc, divider.bounds().center(), {divider.bounds().center().x + 40, 100.f});
    checkBox(side, 0, 0, 140, 300);
    checkBox(view, 141, 0, 259, 300);
    CHECK(changes > 0);

    drag(doc, divider.bounds().center(), {5, 100});
    CHECK(side.bounds().w == Approx(60));
    drag(doc, divider.bounds().center(), {395, 100});
    CHECK(view.bounds().w == Approx(50));

    click(doc, divider.bounds().center());
    click(doc, divider.bounds().center());
    doc.update(0.f);
    CHECK(side.bounds().w == Approx(100));
}

TEST_CASE("a divider between two that grow shares the room anew, and a resize keeps the shares") {

    ui::Document doc(400, 301);
    auto& column = box(doc.root(), "display: flex; flex-direction: column; flex: 1");
    auto& a = box(column, "flex: 1");
    auto& divider = column.add<ui::Divider>();
    auto& b = box(column, "flex: 1");
    doc.update(0.f);
    doc.update(0.f);
    checkBox(a, 0, 0, 400, 150);
    drag(doc, divider.bounds().center(), {200.f, 100.5f});
    checkBox(a, 0, 0, 400, 100);
    checkBox(b, 0, 101, 400, 200);
    doc.setSize(400, 601);
    doc.update(0.f);
    checkBox(a, 0, 0, 400, 200);
    checkBox(b, 0, 201, 400, 400);
}

TEST_CASE("an application's class names are its own") {

    const auto everything = [](const char* css) {
        auto doc = std::make_unique<ui::Document>(1000.f, 600.f);
        doc->addStyleSheet(css);
        auto& dock = doc->add<ui::Dock>();
        auto& a = dock.addPanel("A");
        a.slider("Slider", 3.f, 0.f, 10.f, {});
        a.checkbox("Checkbox", true, {});
        a.section("Section").label("text");
        a.body().add<ui::Switch>("Switch", true);
        a.body().add<ui::Progress>(0.5f);
        dock.addPanel("B", ui::Dock::Side::Right).body().add<ui::Tabs>().addPage("Page").label("text");
        dock.addPanel("C", ui::Dock::Side::Bottom).setCollapsed(true);
        dock.addPanel("D", ui::Dock::Side::None);
        doc->update(0.f);
        doc->update(0.f);
        return doc;
    };
    const auto plain = everything("");
    const auto styled = everything(".title, .body, .name, .control, .header, .bar, .pages, .box, .track, .knob, .fill, .thumb, .left, .right, .bottom, "
                                   ".corner, .middle, .center, .collapsed, .upright { border: 7px solid red; height: 50px }");
    const auto &a = plain->update(0.f).primitives, &b = styled->update(0.f).primitives;
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        REQUIRE(a[i].rect[0] == b[i].rect[0]);
        REQUIRE(a[i].rect[1] == b[i].rect[1]);
        REQUIRE(a[i].rect[3] == b[i].rect[3]);
    }
}

TEST_CASE("a row fits a narrow side") {

    ui::Document doc(200, 200);
    auto& dock = doc.add<ui::Dock>();
    dock.setSideSize(ui::Dock::Side::Left, 10);
    auto& panel = dock.addPanel("Panel");
    auto& slider = panel.slider("Axis 1", 3.f, 0.f, 10.f, {});
    doc.update(0.f);
    doc.update(0.f);
    const auto& number = *slider.parent()->children().back();
    CHECK(panel.bounds().w == Approx(180));
    CHECK(slider.bounds().w >= 39);
    CHECK(number.bounds().right() <= panel.bounds().right() - 11);
}

TEST_CASE("a panel is pulled by its edges and folds to its title all the same") {

    ui::Document doc(400, 300);
    auto& panel = doc.add<ui::Panel>("Panel");
    panel.setStyle("left: 100px; top: 50px; width: 150px; height: 100px");
    panel.setResizable().setCollapsible();
    panel.label("text");
    doc.update(0.f);
    checkBox(panel, 100, 50, 150, 100);

    drag(doc, {249, 149}, {289, 169});
    checkBox(panel, 100, 50, 190, 120);
    drag(doc, {101, 100}, {81, 100});// the left edge, the right one stays
    checkBox(panel, 80, 50, 210, 120);
    drag(doc, {289, 100}, {120, 100});
    CHECK(panel.bounds().w == Approx(140));

    panel.setCollapsed(true);
    doc.update(0.f);
    CHECK(panel.bounds().h < 45);
    panel.setCollapsed(false);
    doc.update(0.f);
    CHECK(panel.bounds().h == Approx(120));
}

TEST_CASE("panels dock at the sides, and the view is what they leave") {

    ui::Document doc(1000, 600);
    auto& dock = doc.add<ui::Dock>();
    doc.update(0.f);
    doc.update(0.f);
    checkBox(dock.center(), 0, 0, 1000, 600);
    CHECK(doc.elementAt({500, 300}) == nullptr);

    auto& a = dock.addPanel("A");
    auto& b = dock.addPanel("B");
    auto& c = dock.addPanel("C", ui::Dock::Side::Bottom);
    for (auto* p : {&a, &b, &c}) p->label("text");
    doc.update(0.f);
    doc.update(0.f);
    checkBox(dock.center(), 300, 0, 700, 400);// its borders lie on the panels
    CHECK(a.bounds().w == Approx(300));
    CHECK(b.bounds().y == Approx(a.bounds().bottom() + 1));
    CHECK(b.bounds().bottom() == Approx(400));// the last one fills the side
    checkBox(c, 0, 400, 1000, 200);
    CHECK(doc.elementAt({500, 200}) == nullptr);

    // Hidden, it takes its border with it; the side goes with its last panel.
    c.setVisible(false);
    doc.update(0.f);
    doc.update(0.f);
    checkBox(dock.center(), 300, 0, 700, 600);
    a.setVisible(false);
    doc.update(0.f);
    CHECK(b.bounds().y == Approx(0));
    b.setVisible(false);
    doc.update(0.f);
    doc.update(0.f);
    checkBox(dock.center(), 0, 0, 1000, 600);
}

TEST_CASE("a panel is dragged out, across and back in between") {

    using Side = ui::Dock::Side;
    ui::Document doc(1000, 600);
    auto& dock = doc.add<ui::Dock>();
    auto& a = dock.addPanel("A");
    auto& b = dock.addPanel("B");
    auto& c = dock.addPanel("C");
    float v = 1.f;
    for (auto* p : {&a, &b, &c}) p->slider("Value", v, 0, 10);
    doc.update(0.f);
    doc.update(0.f);
    const auto title = [](ui::Panel& p) { return Vector2(p.bounds().x + 40, p.bounds().y + 15); };

    // A click is not a drag, and a double click folds.
    click(doc, title(a));
    CHECK(dock.sideOf(a) == Side::Left);

    // Into the open: it floats where it was let go of.
    drag(doc, title(a), {600, 300});
    CHECK(dock.sideOf(a) == Side::None);
    CHECK(a.bounds().x == Approx(560).margin(1));
    CHECK(a.bounds().y == Approx(285).margin(1));
    CHECK(a.bounds().h < 300);
    CHECK(dock.panels(Side::Left) == std::vector<ui::Panel*>{&b, &c});
    CHECK(b.bounds().y == Approx(0));

    // To a side with nothing in it.
    drag(doc, title(a), {990, 300});
    CHECK(dock.sideOf(a) == Side::Right);
    checkBox(a, 700, 0, 300, 600);
    checkBox(dock.center(), 300, 0, 400, 600);

    // Back between the other two: near the border, and not on the title below it.
    drag(doc, title(a), {150.f, c.bounds().y + 4});
    CHECK(dock.panels(Side::Left) == std::vector<ui::Panel*>{&b, &a, &c});
    CHECK(dock.panels(Side::Right).empty());

    // And to the top within its side.
    drag(doc, title(a), {150, 3});
    CHECK(dock.panels(Side::Left) == std::vector<ui::Panel*>{&a, &b, &c});
    CHECK(v == 1.f);

    // The controls still work, and the window may shrink under a floating one.
    dock.undock(c, {700, 400});
    doc.update(0.f);
    CHECK(dock.sideOf(c) == Side::None);
    doc.setSize(500, 300);
    doc.update(0.f);
    c.remove();
    doc.update(0.f);
    doc.update(0.f);
}

TEST_CASE("a window that shrinks takes its panels along") {

    ui::Document doc(1200, 700);
    doc.add<ui::Element>().setStyle("height: 40px; flex-shrink: 0");
    auto& dock = doc.add<ui::Dock>();
    auto &a = dock.addPanel("A"), &b = dock.addPanel("B", ui::Dock::Side::Right), &c = dock.addPanel("C", ui::Dock::Side::Bottom);
    auto& d = dock.addPanel("D");
    for (int i = 0; i < 4; ++i) d.slider("Value", 1.f, 0.f, 10.f, {});
    dock.undock(d, {800, 250});
    auto& own = doc.add<ui::Panel>("Own");
    own.setMovable().label("text");
    own.setStyle("left: 900px; top: 600px");
    const auto settle = [&](float w, float h) {
        doc.setSize(w, h);
        for (int i = 0; i < 3; ++i) doc.update(0.f);
    };
    settle(1200, 700);
    CHECK(d.bounds().x == Approx(800));
    CHECK(d.bounds().y == Approx(290));// from the corner of the dock
    const float height = d.bounds().h;

    settle(640, 420);
    CHECK(dock.center().bounds().w >= 120);
    CHECK(a.bounds().w == Approx(b.bounds().w));
    CHECK(b.bounds().right() == Approx(640));
    CHECK(c.bounds().bottom() == Approx(420));
    for (auto* p : {&d, &own}) {// to be taken hold of again
        CHECK(p->bounds().right() <= 640.5f);
        CHECK(p->title().bounds().bottom() <= 420.5f);
    }
    CHECK(d.bounds().h == Approx(height));

    settle(1200, 700);
    CHECK(a.bounds().w == Approx(300));// what it had before
    CHECK(c.bounds().h == Approx(200));

    // At the lower edge it runs out of the window, and is not squeezed.
    drag(doc, {d.bounds().x + 40, d.bounds().y + 15}, {600, 690});
    CHECK(dock.sideOf(d) == ui::Dock::Side::Bottom);
    dock.undock(d, {400, 600});
    settle(1200, 700);
    CHECK(d.bounds().h == Approx(height));
    CHECK(d.bounds().y == Approx(640));
}

TEST_CASE("a plot in a panel is threepp's plot, laid out for the size it gets") {

    ui::Document doc(600, 400);
    auto& plot = doc.add<ui::Plot>(ui::Plot::Options{.title = "Speed", .xLabel = "time [s]", .yLabel = "speed [mm/s]", .window = 10});
    plot.setStyle("position: absolute; left: 0; top: 0; width: 500px; height: 300px");
    const auto wanted = plot.addSeries("wanted"), measured = plot.addSeries("measured");
    for (int i = 0; i < 100; ++i) {
        wanted->add(i * 0.1, 40);
        measured->add(i * 0.1, 40 + std::sin(i * 0.3));
    }
    const auto glyphs = [&] {
        const auto& list = doc.update(0.f);
        size_t n = 0;
        for (const auto& p : list.primitives) {
            if (static_cast<int>(p.params[0]) != ui::Primitive::Glyph) continue;
            ++n;
            // Nothing is drawn outside the element.
            REQUIRE(p.rect[0] + p.rect[2] <= 501.f);
            REQUIRE(p.rect[1] + p.rect[3] <= 301.f);
        }
        return n;
    };
    const size_t large = glyphs();
    CHECK(large > 40);// title, legend, axis labels and ticks
    const auto version = doc.update(0.f).version;
    CHECK(doc.update(0.f).version == version);
    measured->add(10, 80);
    CHECK(doc.update(0.f).version != version);
    CHECK(plot.plot()->yLimits().second >= 80);

    plot.setStyle("width: 220px; height: 120px");
    CHECK(glyphs() < large);// fewer ticks
    plot.setStyle("width: 15px; height: 10px");
    glyphs();

    // In a panel it can have all the room there is.
    auto& panel = doc.add<ui::Panel>("Panel");
    panel.setStyle("left: 0; top: 0; width: 400px; height: 390px; max-height: none");
    auto& filling = panel.plot();
    filling.setStyle("flex: 1");
    doc.update(0.f);
    CHECK(filling.bounds().bottom() == Approx(panel.bounds().bottom() - 13));

    // One that is in the scene can be shown here as well.
    auto& same = doc.add<ui::Plot>(plot.plot());
    CHECK(same.plot()->series().size() == 2);
}

// ---- SVG -------------------------------------------------------------------------------

namespace {

    using Ink = std::array<int, 4>;

    // The pixel at (x, y) from the upper left corner.
    Ink pixelOf(const std::shared_ptr<Texture>& texture, int x, int y) {
        auto& image = texture->image();
        const auto& data = image.data<unsigned char>();
        const auto* p = &data[((image.height() - 1 - y) * image.width() + x) * 4];
        return {p[0], p[1], p[2], p[3]};
    }

}// namespace

TEST_CASE("an SVG is drawn in its own colours and in that of the text") {

    const auto svg = ui::Svg::parse(R"x(<svg viewBox="0 0 4 2">
        <rect width="1" height="2"/>
        <rect x="1" width="1" height="2" fill="#ff0000"/>
        <rect x="2" width="1" height="2" fill="currentColor" opacity="0.5"/>
        <path d="M3 1h1" stroke="rgb(0, 0, 255)" stroke-width="1"/>
    </svg>)x");
    REQUIRE(svg);
    CHECK(svg->width() == 4);
    CHECK(svg->height() == 2);
    CHECK_FALSE(svg->inTextColor());

    const auto t = svg->texture(40, 20, {0.f, 1.f, 0.f});
    CHECK(pixelOf(t, 5, 10) == Ink{0, 255, 0, 255});
    CHECK(pixelOf(t, 15, 10) == Ink{255, 0, 0, 255});
    CHECK(pixelOf(t, 25, 10) == Ink{0, 255, 0, 128});
    CHECK(pixelOf(t, 35, 10) == Ink{0, 0, 255, 255});
    CHECK(pixelOf(t, 35, 4)[3] == 0);
    CHECK(pixelOf(t, 35, 5)[3] == 255);// the stroke is one wide, about y = 1
    CHECK(pixelOf(t, 35, 15)[3] == 0);

    // The same again while it is held, and another for another colour or size.
    CHECK(svg->texture(40, 20, {0.f, 1.f, 0.f}) == t);
    CHECK(svg->texture(40, 20, {1.f, 1.f, 0.f}) != t);
    // In a box of another shape it keeps its own.
    const auto tall = svg->texture(40, 40, {});
    CHECK(pixelOf(tall, 15, 5)[3] == 0);
    CHECK(pixelOf(tall, 15, 20)[3] == 255);
}

TEST_CASE("SVG holes, turns and strokes that a transform widens") {

    const auto alpha = [](const char* inside, int x, int y) {
        const auto svg = ui::Svg::parse(std::string(R"(<svg viewBox="0 0 10 10">)") + inside + "</svg>");
        REQUIRE(svg);
        return pixelOf(svg->texture(100, 100), x, y)[3];
    };
    const char* ring = R"(<path d="M0 0h10v10h-10zM3 3h4v4h-4z"/>)";// both the same way round
    CHECK(alpha(ring, 50, 50) == 255);
    CHECK(alpha(R"(<path fill-rule="evenodd" d="M0 0h10v10h-10zM3 3h4v4h-4z"/>)", 50, 50) == 0);
    CHECK(alpha(R"(<path d="M0 0h10v10h-10zM3 3v4h4v-4z"/>)", 50, 50) == 0);
    const char* line = R"x(<g transform="scale(5)"><path d="M0 1h2" stroke="red" stroke-width="1"/></g>)x";
    CHECK(alpha(line, 50, 26) == 255);
    CHECK(alpha(line, 50, 24) == 0);
    CHECK(alpha(R"(<circle cx="5" cy="5" r="4" fill="none" stroke="red"/>)", 50, 10) == 255);
    CHECK(alpha(R"(<circle cx="5" cy="5" r="4" fill="none" stroke="red"/>)", 50, 50) == 0);
    // Out of the picture on every side.
    CHECK(alpha(R"(<rect x="-50" y="-50" width="100" height="100"/>)", 0, 99) == 255);
}

TEST_CASE("the size of an SVG, and files that are none") {

    const auto size = [](const char* text) {
        const auto svg = ui::Svg::parse(text);
        return svg ? std::pair{svg->width(), svg->height()} : std::pair{-1.f, -1.f};
    };
    CHECK(size(R"(<svg width="48px" height="24" viewBox="0 0 24 12"/>)") == std::pair{48.f, 24.f});
    CHECK(size(R"(<svg height="24" viewBox="0 0 24 12"/>)") == std::pair{48.f, 24.f});
    CHECK(size(R"(<svg width="100%" height="100%" viewBox="0,0,24,12"/>)") == std::pair{24.f, 12.f});
    CHECK(size(R"(<svg width="1in" height="36pt"/>)") == std::pair{96.f, 48.f});
    CHECK(size(R"(<svg><rect x="5" y="5" width="20" height="10"/></svg>)") == std::pair{20.f, 10.f});
    CHECK(size("<svg/>") == std::pair{1.f, 1.f});
    CHECK(size("nothing of the kind").first == -1.f);
    CHECK(size("").first == -1.f);
    // What is no number in it is passed over.
    CHECK(size(R"(<svg viewBox="none" width="-"><rect width="20" height="10"/></svg>)") == std::pair{20.f, 10.f});
    CHECK(size(R"(<svg viewBox="+0 +0 24 12"/>)") == std::pair{24.f, 12.f});
    CHECK(size(R"x(<svg viewBox="0 0 2 1"><linearGradient id="a"><stop offset="x" stop-opacity="none"/></linearGradient><rect width="2" height="1" fill="url(#a)"/></svg>)x") == std::pair{2.f, 1.f});
    CHECK_FALSE(ui::Svg::load("no such file.svg"));
}

TEST_CASE("a gradient is drawn in its average colour") {

    const auto svg = ui::Svg::parse(R"x(<svg viewBox="0 0 1 1">
        <defs><linearGradient id="a"><stop offset="0" stop-color="#ff0000"/><stop offset="100%" style="stop-color:#0000ff"/></linearGradient>
        <radialGradient id="b" href="#a"/></defs>
        <rect width="1" height="1" fill="url(#b)"/></svg>)x");
    CHECK(pixelOf(svg->texture(4, 4), 2, 2) == Ink{128, 0, 128, 255});
    const auto missing = ui::Svg::parse(R"x(<svg viewBox="0 0 1 1"><rect width="1" height="1" fill="url(#no) #00ff00"/></svg>)x");
    CHECK(pixelOf(missing->texture(4, 4), 2, 2) == Ink{0, 255, 0, 255});
}

TEST_CASE("icons in markup, with the text they stand next to") {

    ui::Document doc(400, 200);
    doc.load(R"(<button id="save"><svg id="icon" class="small" viewBox="0 0 24 12" width="48"><g><svg/><title>no</title></g>
                <path d="M0 0h24v12H0z"/></svg>Save</button><p id="after">after</p>)");
    doc.addStyleSheet("#save { color: #ff0000; transition: 0ms } #save:hover { color: #00ff00 }");
    doc.update(0.f);
    auto* icon = doc.find<ui::ImageView>("icon");
    REQUIRE(icon);
    CHECK(icon->type() == "svg");
    CHECK(icon->bounds().w == Approx(48));
    CHECK(icon->bounds().h == Approx(24));
    REQUIRE(doc.find("after"));
    REQUIRE(doc.find("save")->children().size() == 2);

    const auto center = icon->bounds().center();
    const auto colour = [&] {
        doc.update(0.f);
        doc.update(1.f);
        const auto& list = doc.update(0.f);
        std::vector<unsigned char> rgba(400 * 200 * 4, 0);
        list.rasterize(rgba, 400, 200);
        const auto* p = &rgba[(static_cast<size_t>(center.y) * 400 + static_cast<size_t>(center.x)) * 4];
        return Ink{p[0], p[1], p[2], p[3]};
    };
    CHECK(colour() == Ink{255, 0, 0, 255});
    doc.pointerMove(center);
    CHECK(colour() == Ink{0, 255, 0, 255});

    int clicks = 0;
    doc.find("save")->onClick([&] { ++clicks; });
    click(doc, center);
    CHECK(clicks == 1);

    // One side given, the other follows; both, and it stays in shape within.
    icon->setStyle("height: 30px");
    doc.update(0.f);
    CHECK(icon->bounds().w == Approx(60));
    icon->setStyle("height:; width: 100px");
    doc.update(0.f);
    CHECK(icon->bounds().h == Approx(50));
}

// ---- With the rest of threepp ----------------------------------------------------------

namespace {

    class Window: public PeripheralsEventSource {
    public:
        [[nodiscard]] WindowSize size() const override { return {400, 300}; }
        void move(float x, float y) { onMouseMoveEvent({x, y}); }
        void down(float x, float y) { onMousePressedEvent(0, {x, y}, MouseAction::PRESS); }
        void up(float x, float y) { onMousePressedEvent(0, {x, y}, MouseAction::RELEASE); }
        void scroll(float by) { onMouseWheelEvent({0.f, by}); }
        void press(Key key) { onKeyEvent({key, 0, 0}, KeyAction::PRESS); }
        void release(Key key) { onKeyEvent({key, 0, 0}, KeyAction::RELEASE); }
        void type(char32_t c) { onTextEvent(c); }
    };

}// namespace

TEST_CASE("text that could not be copied is not cut away") {

    // A browser may refuse the clipboard.
    struct Browser: Window {
        bool allows{false};
        std::string copied;
        bool setClipboardText(const std::string& text) override {
            if (allows) copied = text;
            return allows;
        }
    } window;
    ui::Document doc(window);
    doc.setSize(400, 300);
    auto& field = doc.add<ui::TextField>("keep me");
    doc.update(0.f);
    doc.focus(&field);

    doc.key(Key::A, true, ui::InputEvent::Control);
    doc.key(Key::X, true, ui::InputEvent::Control);
    CHECK(field.text() == "keep me");

    window.allows = true;
    doc.key(Key::X, true, ui::InputEvent::Control);
    CHECK(field.text().empty());
    CHECK(window.copied == "keep me");
}

TEST_CASE("the canvas's listeners hear only what is not the interface's") {

    Window window;
    int downs = 0, ups = 0, moves = 0, wheels = 0, keys = 0, releases = 0;
    window.onMouseDown([&](int, Vector2) { ++downs; });
    window.onMouseUp([&](int, Vector2) { ++ups; });
    window.onMouseMove([&](Vector2) { ++moves; });
    window.onMouseWheel([&](Vector2) { ++wheels; });
    window.onKeyPressed([&](KeyEvent) { ++keys; });
    window.onKeyReleased([&](KeyEvent) { ++releases; });
    {
        ui::Document doc(window);
        doc.setSize(400, 300);
        auto& field = doc.add<ui::TextField>("");
        field.setStyle("position: absolute; left: 0; top: 0; width: 100px; height: 30px");
        doc.update(0.f);

        window.move(50, 15);
        window.down(50, 15);
        window.move(300, 200);// a drag from the interface stays the interface's
        window.up(300, 200);
        window.move(50, 15);
        window.scroll(1);
        CHECK(downs + ups + moves + wheels == 0);

        window.press(Key::W);
        window.type(U'w');
        CHECK(keys == 0);
        CHECK(field.text() == "w");
        // Typed in a field, it is not the program's W either.
        CHECK_FALSE(window.isKeyDown(Key::W));
        CHECK(window.isKeyHeld(Key::W));
        window.release(Key::W);
        CHECK(releases == 1);

        window.move(300, 200);
        window.down(300, 200);// the scene's, and the keyboard goes back with it
        CHECK(downs == 1);
        CHECK_FALSE(doc.wantsKeyboard());
        window.move(50, 15);// a drag from the scene goes on over the interface
        window.up(50, 15);
        CHECK(moves == 2);
        CHECK(ups == 1);
        window.press(Key::W);
        CHECK(keys == 1);
    }
    window.down(50, 15);// the document is gone
    CHECK(downs == 2);
}

TEST_CASE("a drag hears of the keys that are held") {

    Window window;
    ui::Document doc(window);
    doc.setSize(400, 300);
    auto& a = box(doc.root(), "height: 100px; background: black");
    int moved = 0, released = 0;
    a.on(ui::InputEvent::Type::PointerMove, [&](ui::InputEvent& e) { moved = e.mods; });
    a.on(ui::InputEvent::Type::PointerUp, [&](ui::InputEvent& e) { released = e.mods; });
    doc.update(0.f);
    window.down(50, 15);
    window.move(60, 15);
    CHECK(moved == 0);
    window.press(Key::LEFT_SHIFT);
    window.move(70, 15);
    CHECK(moved == ui::InputEvent::Shift);
    window.release(Key::LEFT_SHIFT);
    window.press(Key::LEFT_ALT);
    window.move(80, 15);
    window.up(80, 15);
    CHECK(moved == ui::InputEvent::Alt);
    CHECK(released == ui::InputEvent::Alt);
}

TEST_CASE("an anchored element stands where the camera sees its point") {

    ui::Document doc(400, 200);
    PerspectiveCamera camera(90, 2.f, 0.1f, 100);
    camera.position.z = 10;
    camera.updateMatrixWorld();
    auto object = Group::create();
    object->position.set(5, 0, 0);

    auto& tag = doc.add<ui::Element>();
    tag.setStyle("width: 40px; height: 20px; background: black");
    doc.anchor(tag, object, camera);
    doc.update(0.f);
    doc.update(0.f);
    // tan(45 deg) at 10 away: 10 units is half the height, 100 px.
    checkBox(tag, 200 + 50 - 20, 100 - 10, 40, 20);

    tag.setStyle("translate: -50% -100%");
    doc.update(0.f);
    checkBox(tag, 200 + 50 - 40, 100 - 30, 40, 20);

    object->position.z = 20;
    doc.update(0.f);
    CHECK(doc.elementAt({250, 100}) == nullptr);
    object.reset();
    doc.update(0.f);
    tag.remove();
    doc.update(0.f);
}

TEST_CASE("an anchored element goes behind the interface, whatever was added first") {

    ui::Document doc(400, 200);
    PerspectiveCamera camera(90, 2.f, 0.1f, 100);
    camera.position.z = 10;
    camera.updateMatrixWorld();

    auto& dock = box(doc.root(), "position: absolute; left: 0; top: 0; width: 200px; height: 200px; background: #0000ff");
    auto& tag = box(doc.root(), "width: 40px; height: 20px; background: #ff0000");
    doc.anchor(tag, Vector3(), camera);// half of it under the dock's edge
    doc.update(0.f);
    doc.update(0.f);
    CHECK(Picture(doc).at(190, 100).b == 255);
    CHECK(Picture(doc).at(210, 100).r == 255);
    CHECK(doc.elementAt({190, 100}) == &dock);// and the pointer goes by what shows
    CHECK(doc.elementAt({210, 100}) == &tag);

    tag.setStyle("z-index: 1");// unless it is asked to stand in front
    CHECK(Picture(doc).at(190, 100).r == 255);
}

TEST_CASE("a surface is clicked through the camera") {

    Window window;
    PerspectiveCamera camera(90, 4.f / 3.f, 0.1f, 100);
    camera.position.z = 1;
    camera.updateMatrixWorld();

    ui::Surface screen(200, 100, 1);
    int clicks = 0;
    auto& button = screen.ui().add<ui::Button>("Go", [&] { ++clicks; });
    button.setStyle("position: absolute; right: 0; bottom: 0; width: 50px; height: 30px");
    CHECK(screen.update(0.f));
    CHECK_FALSE(screen.update(0.f));
    screen.mesh()->updateMatrixWorld();
    screen.usePointer(window, camera);

    // The mesh is 1 x 0.5 at the origin; its bottom right corner lies at
    // (0.5, -0.25), which is 75 px right and 37.5 px down of the middle.
    window.move(200 + 70, 150 + 33);
    window.down(200 + 70, 150 + 33);
    window.up(200 + 70, 150 + 33);
    CHECK(clicks == 1);
    CHECK(screen.update(0.2f));// the hover

    // The picture is upright: the button is at the bottom, which is row 0.
    const auto& data = screen.texture()->image().data<unsigned char>();
    CHECK(data[(5 * 200 + 180) * 4 + 3] == 255);
    CHECK(data[(95 * 200 + 180) * 4 + 3] == 0);
}

TEST_CASE("markup makes the widgets it names") {

    ui::Document doc(400, 300);
    doc.load(R"(
        <!-- a panel -->
        <style> #hud { width: 200px } gauge { height: 33px } </style>
        <div id="hud" class="dark big" style="padding: 4px">
            <h2>Speed &amp; heading</h2>
            Plain <b>bold</b> text
            <button id="go" disabled>Go &#8594;</button>
            <input id="gain" type="range" min="0" max="2" value="1.5">
            <input id="on" type="checkbox" checked />
            <select id="mode"><option>A</option><option selected>B</option></select>
            <gauge></gauge>
            <p>One<br>two</p>
        </div>
    )");
    auto* hud = doc.find("hud");
    REQUIRE(hud);
    CHECK(hud->hasClass("big"));
    CHECK(hud->children()[0]->text() == "Speed & heading");
    CHECK(hud->children()[1]->text() == "Plain");
    REQUIRE(doc.find<ui::Button>("go"));
    CHECK(doc.find("go")->text() == "Go \xE2\x86\x92");
    CHECK(doc.find("go")->disabled());
    REQUIRE(doc.find<ui::Slider>("gain"));
    CHECK(doc.find<ui::Slider>("gain")->value() == 1.5f);
    CHECK(doc.find<ui::Checkbox>("on")->value());
    CHECK(doc.find<ui::Select>("mode")->index() == 1);
    doc.update(0.f);
    CHECK(hud->bounds().w == 200.f);
    CHECK(hud->children().back()->text() == "One\ntwo");

    // The text of a panel stands under its title.
    doc.load("<panel id='info' title='Info'>Hello</panel><section id='more' title='More'>Hello</section>");
    for (const char* id : {"info", "more"}) {
        auto* panel = doc.find<ui::Fields>(id);
        REQUIRE(panel);
        REQUIRE(panel->body().children().size() == 1);
        CHECK(panel->body().children()[0]->text() == "Hello");
    }
    CHECK(doc.find("info")->text() == "Info");

    // What is broken is read as far as it goes.
    doc.load("<div><span>unclosed");
    doc.load("</div>< 3 &nope; <button title='x");
    doc.update(0.f);
}
