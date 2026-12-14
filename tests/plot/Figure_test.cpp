#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/plot/plot.hpp"
#include "threepp/ui/ui.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

using namespace threepp;
using namespace threepp::plot;
using Catch::Approx;

namespace {

    struct Picture {
        int w{}, h{};
        std::vector<unsigned char> rgba;

        explicit Picture(const Figure& figure, float scale = 1): rgba(figure.pixels(w, h, scale)) {}

        [[nodiscard]] std::array<int, 3> at(int x, int y) const {
            const auto* p = &rgba[(static_cast<size_t>(y) * w + x) * 4];
            return {p[0], p[1], p[2]};
        }
        // Pixels of about that colour.
        [[nodiscard]] int count(std::uint32_t rgb, int within = 12) const {
            int n = 0;
            for (size_t i = 0; i < rgba.size(); i += 4) {
                n += std::abs(rgba[i] - static_cast<int>(rgb >> 16 & 255)) <= within && std::abs(rgba[i + 1] - static_cast<int>(rgb >> 8 & 255)) <= within && std::abs(rgba[i + 2] - static_cast<int>(rgb & 255)) <= within;
            }
            return n;
        }
    };

    constexpr std::uint32_t kFirst = 0x338ced, kSecond = 0xe76624;// of the dark theme

    // A view of 800 by 500 that is used by hand. With THREEPP_PLOT_DUMP set to a folder,
    // what it shows is written there.
    struct Desk {
        ui::Document doc{800, 500};
        View& view;

        explicit Desk(const Figure& figure): view(doc.add<View>(figure)) {
            view.setStyle("width: 800px; height: 500px");
            step();
        }
        void step(int frames = 1) {
            for (int i = 0; i < frames; ++i) doc.update(1.f / 60.f);
        }
        void dump(const std::string& name) {
            const char* folder = std::getenv("THREEPP_PLOT_DUMP");
            if (!folder) return;
            std::vector<unsigned char> rgba(1600 * 1000 * 4);
            doc.setSize(1600, 1000, 2);
            for (size_t i = 0; i < rgba.size(); i += 4) rgba[i] = rgba[i + 1] = 27, rgba[i + 2] = 30, rgba[i + 3] = 255;
            doc.update(0.f).rasterize(rgba, 1600, 1000);
            std::ofstream out(std::filesystem::path(folder) / (name + ".ppm"), std::ios::binary);
            out << "P6 1600 1000 255\n";
            for (size_t i = 0; i < rgba.size(); i += 4) out.write(reinterpret_cast<const char*>(&rgba[i]), 3);
            doc.setSize(800, 500, 1);
            step();
        }
    };

    double span(const Range& r) { return std::abs(r.second - r.first); }

}// namespace

TEST_CASE("a figure takes any container of numbers") {

    Figure fig;
    const std::vector<float> xs{0, 1, 2};
    const std::array<int, 3> ys{3, 1, 2};
    const auto line = fig.line(xs, ys, {.label = "a"});
    REQUIRE(line->size() == 3);
    CHECK(line->ys()[0] == 3);
    CHECK(line->label() == "a");

    // Two lists of numbers, also where they begin with zero.
    CHECK(fig.line({0, 1, 2}, {0, 1, 4})->size() == 3);
    CHECK(fig.line({5, 6, 7, 8})->xs()[3] == 3);
    CHECK(fig.marks().size() == 3);

    CHECK_THROWS_AS(fig.line({1, 2}, {1, 2, 3}), std::invalid_argument);
    CHECK_THROWS_AS(fig.bars({"a"}, {1, 2}), std::invalid_argument);
    CHECK_THROWS_AS(fig.heatmap(Grid(2, 2, {1, 2, 3})), std::invalid_argument);
    CHECK_THROWS_AS(Colormap("jet"), std::invalid_argument);
    CHECK_THROWS_AS(Ink("no colour"), std::invalid_argument);
    CHECK_THROWS_AS(fig.xFormat("%s"), std::invalid_argument);
    CHECK_THROWS_AS(fig.xFormat("%d"), std::invalid_argument);
    CHECK_THROWS_AS(fig.xFormat("%f and %f"), std::invalid_argument);
}

TEST_CASE("limits follow the data and end on ticks that are near") {

    Figure fig;
    fig.line({0, 10}, {0.5, 97});
    Picture{fig};
    CHECK(fig.xLimits() == Range{0, 10});
    CHECK(fig.yLimits().first == 0);
    CHECK(fig.yLimits().second == 100);

    fig.clear();
    fig.line({0, 10}, {1000.2, 1000.9});// far from zero, which stays out of it
    Picture{fig};
    CHECK(fig.yLimits().first > 1000);
    CHECK(fig.yLimits().second < 1001.1);

    fig.clear();
    fig.bars({"a", "b"}, {3, 7});
    Picture{fig};
    CHECK(fig.yLimits().first == 0);

    fig.yLimits(-5, 5).xLimits(2, 1);
    Picture{fig};
    CHECK(fig.yLimits() == Range{-5, 5});
    CHECK(fig.xLimits() == Range{2, 1});

    // Nothing, one point, and nothing but gaps.
    Figure empty;
    CHECK_NOTHROW(Picture{empty});
    empty.line({3}, {4});
    Picture{empty};
    CHECK(span(empty.yLimits()) > 0);
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    Figure gaps;
    gaps.line({1, 2, 3}, {nan, inf, nan});
    gaps(0, 1).yLog().line({1, 2}, {-1, 0});
    gaps(0, 2).histogram({});
    gaps(0, 3).heatmap(Grid(2, 2, {nan, nan, nan, nan}));
    gaps(1, 0).surface(Grid(2, 2, {nan, 1, 1, 1}));
    gaps(1, 1).pie({"a"}, {0});
    gaps(1, 2).box({"a"}, {Values{}});
    gaps(1, 3).scatter3({nan}, {1}, {1});
    CHECK_NOTHROW(Picture{gaps});
}

TEST_CASE("what is drawn is where the data is") {

    Figure fig({.width = 400, .height = 300});
    fig.line({0, 1}, {0, 0}, {.width = 4});
    fig.yLimits(-1, 1).bare();
    const Picture p(fig);
    // Across the middle of the plot, from side to side.
    CHECK(p.at(200, 149) == std::array{0x33, 0x8c, 0xed});
    CHECK(p.at(200, 100) == std::array{0x19, 0x19, 0x19});
    CHECK(p.count(kFirst) > 1200);

    // A translucent line is as translucent where its segments meet.
    Figure faint({.width = 400, .height = 300});
    const auto x = Values::linspace(0, 1, 300);
    faint.line(x, x.map([](double v) { return 0.3 * std::sin(6 * v); }), {.color = 0xffffff, .width = 6, .opacity = 0.5f});
    faint.yLimits(-1, 1).bare();
    const Picture q(faint);
    int most = 0;
    for (int i = 20; i < 380; ++i) {
        for (int j = 20; j < 280; ++j) most = std::max(most, q.at(i, j)[0]);
    }
    CHECK(most == Approx((0x19 + 255) / 2).margin(3));
}

TEST_CASE("a long line keeps its extremes") {

    std::vector<double> xs, ys;
    for (int i = 0; i < 400000; ++i) {
        xs.push_back(i);
        ys.push_back(i == 123456 ? 9 : std::sin(i * 0.01));
    }
    Figure fig({.width = 500, .height = 300});
    fig.line(xs, ys, {.width = 1});
    fig.yLimits(-2, 10).bare();
    const Picture p(fig);
    // The one high sample reaches up to nine of twelve.
    int top = p.h;
    for (int y = p.h - 1; y >= 0; --y) {
        for (int x = 0; x < p.w; ++x) {
            if (p.at(x, y)[2] > 120) top = y;
        }
    }
    CHECK(top < 50);
}

TEST_CASE("live data in a window lets go of what is old") {

    Figure fig;
    fig.window(10);
    const auto line = fig.line({.label = "speed"});
    const auto before = fig.version();
    for (int i = 0; i < 100000; ++i) line->add(i * 0.01, std::sin(i * 0.01));
    CHECK(fig.version() > before);
    CHECK(line->size() < 1010);
    Picture{fig};
    CHECK(fig.xLimits().second == Approx(999.99));
    CHECK(span(fig.xLimits()) == Approx(10));

    line->add(0, 1);// starts over
    CHECK(line->size() == 1);
}

TEST_CASE("every kind of mark draws something, in every theme") {

    const Grid field([](double x, double y) { return std::sin(x) * y; }, {0, 6}, {-1, 1}, 30, 20);
    const auto t = Values::linspace(0, 6, 60);
    const auto s = t.map([](double v) { return std::sin(v); });
    Values noise = Values::linspace(0, 4000, 4000).map([](double v) { return std::sin(v * v); });

    const std::vector<std::pair<const char*, std::function<void(Figure&)>>> kinds{
            {"line", [&](Figure& f) { f.line(t, s, {.dash = Dash::DashDot, .fill = 0.2f, .marker = Marker::Star, .step = Step::Middle, .values = t}); }},
            {"scatter", [&](Figure& f) { f.scatter(t, s, {.sizes = t, .values = s, .trend = true}); }},
            {"stem", [&](Figure& f) { f.stem(t, s); }},
            {"errors", [&](Figure& f) { f.errorBars(t, s, t, {.low = s.map([](double v) { return v * v; })}); }},
            {"band", [&](Figure& f) { f.band(t, s, s.map([](double v) { return v + 1; }), {.edge = 1}); }},
            {"stack", [&](Figure& f) { f.stack(t, {t, t}, {.labels = {"a", "b"}, .share = true}); }},
            {"bars", [&](Figure& f) { f.bars({"a", "b"}, {1, -2}, {.numbers = true}); f.bars({"a", "b"}, {3, -1}, {.stacked = true}); }},
            {"ranges", [&](Figure& f) { f.bars({"a", "b"}, {4, 7}, {.horizontal = true, .from = {1, 3}}); }},
            {"pie", [&](Figure& f) { f.pie({"a", "b"}, {1, 2}, {.hole = 0, .middle = "x"}); }},
            {"histogram", [&](Figure& f) { f.histogram(noise, {.density = true, .curve = true}); }},
            {"box", [&](Figure& f) { f.box({"a", "b"}, {noise, s}, {.horizontal = true}); }},
            {"violin", [&](Figure& f) { f.violin({"a", "b"}, {noise, s}, {.points = true}); }},
            {"hexbin", [&](Figure& f) { f.hexbin(noise, noise.map([](double v) { return v * v; }), {.log = true}); }},
            {"heatmap", [&](Figure& f) { f.heatmap(field, {.map = "balance"}); }},
            {"smooth", [&](Figure& f) { f.heatmap(field, {.smooth = true}); }},
            {"contour", [&](Figure& f) { f.contour(field, {.numbers = true}); }},
            {"lines", [&](Figure& f) { f.contour(field, {.at = {-0.5, 0, 0.5}, .fill = false}); }},
            {"table", [&](Figure& f) { f.table({"a", "b"}, {"c", "d", "e"}, {{1, 2, 3}, {4, 5, 6.5}}, {.bar = true}); }},
            {"image", [&](Figure& f) { f.image(Image(std::vector<unsigned char>{255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9}, 2, 2)); }},
            {"arrows", [&](Figure& f) { f.arrows(t, s, s, t, {.map = Colormap("plasma")}); }},
            {"streamlines", [&](Figure& f) { f.streamlines(field, Grid([](double x, double) { return std::cos(x); }, {0, 6}, {-1, 1}, 30, 20)); }},
            {"spectrum", [&](Figure& f) { f.spectrum(noise, 1000); f.xLog(); }},
            {"spectrogram", [&](Figure& f) { f.spectrogram(noise, 1000); }},
            {"polar", [&](Figure& f) { f.polar().line(t, t, {.fill = 0.3f}); }},
            {"notes", [&](Figure& f) { f.line(t, s); f.hline(0.5, {.label = "limit"}); f.vline(2, {.label = "start"}); f.hspan(-1, 0, {.label = "low"}); f.vspan(3, 4, {.label = "night"}); f.note(1, 0.8, "here"); f.text(5, 0, "x^{2}"); }},
            {"time", [&](Figure& f) { f.line(t.map([](double v) { return 1.7e9 + v * 1e6; }), s); f.xTime(); }},
            {"surface", [&](Figure& f) { f.surface(field, {.contours = 5, .floor = true, .opacity = 0.7f}); }},
            {"shape", [&](Figure& f) { f.surface(field, field, field, {.color = "tomato"}); }},
            {"scatter3", [&](Figure& f) { f.scatter3(t, s, t, {.values = s, .drop = true}); }},
            {"line3", [&](Figure& f) { f.line3(t, s, t, {.values = s}); }},
            {"bars3", [&](Figure& f) { f.bars3(field); }}};

    for (const auto& [name, put] : kinds) {
        for (const char* theme : {"dark", "paper", "neon"}) {
            CAPTURE(name, theme);
            Figure fig({.width = 360, .height = 240, .theme = Theme::named(theme)});
            put(fig);
            // Besides what the axes are without it.
            Figure without({.width = 360, .height = 240, .theme = Theme::named(theme)});
            const Picture a(fig), b(without);
            size_t differs = 0;
            for (size_t i = 0; i < a.rgba.size(); i += 4) differs += std::abs(a.rgba[i] - b.rgba[i]) + std::abs(a.rgba[i + 1] - b.rgba[i + 1]) + std::abs(a.rgba[i + 2] - b.rgba[i + 2]) > 30;
            CHECK(differs > 400);
            CHECK(a.rgba[3] == 255);
        }
        Figure fig({.width = 360, .height = 240});
        put(fig);
        const auto svg = fig.svg(), pdf = fig.pdf();
        CHECK(svg.starts_with("<svg"));
        CHECK(svg.ends_with("</svg>\n"));
        CHECK(svg.find(" nan") == std::string::npos);
        CHECK(pdf.starts_with("%PDF-1.5"));
        CHECK(pdf.ends_with("%%EOF\n"));
    }
}

TEST_CASE("plots of a column share their sides, and a hidden mark keeps its colour") {

    Figure fig({.width = 600, .height = 600});
    fig.line({0, 1}, {0, 1});
    fig(1, 0).line({0, 1}, {0, 250000});
    const auto second = fig.line({0, 1}, {1, 0});
    fig.marks().front()->setVisible(false);
    const Picture p(fig);
    CHECK(p.count(kSecond) > 100);

    // The left side of both plots is where their lowest line begins.
    const auto left = [&](int y0, int y1) {
        for (int x = 0; x < p.w; ++x) {
            int n = 0;
            for (int y = y0; y < y1; ++y) n += p.at(x, y) != std::array{0x19, 0x19, 0x19};
            if (n > (y1 - y0) * 0.7) return x;
        }
        return -1;
    };
    CHECK(left(60, 220) == left(360, 520));

    CHECK(fig.cells().size() == 2);
    CHECK_THROWS_AS(fig(-1, 0), std::invalid_argument);
}

TEST_CASE("a figure is saved by its extension") {

    const auto folder = std::filesystem::temp_directory_path() / "threepp_figure_test";
    Figure fig({.title = "Saved", .width = 200, .height = 100});
    fig.line({1, 2, 3});
    for (const auto& [name, begins] : {std::pair{"a.png", "\x89PNG"}, std::pair{"b.SVG", "<svg"}, std::pair{"c.pdf", "%PDF"}}) {
        fig.save(folder / name);
        std::ifstream in(folder / name, std::ios::binary);
        std::string four(4, ' ');
        in.read(four.data(), 4);
        CHECK(four == begins);
    }
    CHECK_THROWS_AS(fig.save(folder / "d.bmp"), std::runtime_error);
    std::filesystem::remove_all(folder);

    int w = 0, h = 0;
    (void) fig.pixels(w, h, 3);
    CHECK(w == 600);
    CHECK(h == 300);
}

TEST_CASE("the mouse zooms, moves, reads and hides") {

    Figure fig({.title = "By hand"});
    const auto t = Values::linspace(0, 10, 200);
    fig.line(t, t.map([](double v) { return std::sin(v); }), {.label = "sine"});
    fig.line(t, t.map([](double v) { return std::cos(v); }), {.label = "cosine"});
    fig.xLabel("time [s]");
    Desk desk(fig);
    const Range x = fig.xLimits(), y = fig.yLimits();

    SECTION("reading") {
        desk.doc.pointerMove({400, 250});
        desk.step();
        desk.dump("hover");
        desk.doc.pointerLeave();
        desk.step();
    }

    SECTION("the wheel zooms about the pointer") {
        desk.doc.pointerMove({400, 250});
        CHECK(desk.doc.wheel({0, 2}));
        desk.step(60);
        CHECK(span(fig.xLimits()) == Approx(span(x) * 0.82 * 0.82).epsilon(0.02));
        CHECK(span(fig.yLimits()) == Approx(span(y) * 0.82 * 0.82).epsilon(0.02));
        desk.dump("zoomed");
        // And twice on the same place goes back.
        desk.doc.pointerDown();
        desk.doc.pointerUp();
        desk.doc.pointerDown();
        desk.doc.pointerUp();
        desk.step(90);
        CHECK(fig.xLimits() == x);
        CHECK(fig.yLimits() == y);
    }

    SECTION("over an axis, along it alone") {
        desk.doc.pointerMove({400, 472});
        desk.doc.wheel({0, 1});
        desk.step(60);
        CHECK(span(fig.xLimits()) < span(x) * 0.9);
        CHECK(fig.yLimits() == y);
    }

    SECTION("a drag moves the view") {
        desk.doc.pointerMove({400, 250});
        desk.doc.pointerDown();
        desk.doc.pointerMove({300, 250});
        desk.step();
        desk.doc.pointerUp();
        CHECK(fig.xLimits().first > x.first + 0.5);
        CHECK(span(fig.xLimits()) == Approx(span(x)));
        CHECK(span(fig.yLimits()) == Approx(span(y)));
    }

    SECTION("a drag with Shift zooms to a box") {
        desk.doc.pointerMove({300, 150});
        desk.doc.pointerDown(0, ui::InputEvent::Shift);
        desk.doc.pointerMove({500, 350});
        desk.step();
        desk.dump("box");
        desk.doc.pointerUp(0, ui::InputEvent::Shift);
        desk.step(90);
        CHECK(span(fig.xLimits()) < span(x) * 0.4);
        CHECK(span(fig.yLimits()) < span(y) * 0.7);
    }

    SECTION("a name in the legend hides its line") {
        // Wherever it is: the first place in the row above the plot that takes it.
        bool hidden = false;
        for (int at = 20; at < 400 && !hidden; at += 10) {
            desk.doc.pointerMove({static_cast<float>(at), 60.f});
            desk.step();
            desk.doc.pointerDown();
            desk.doc.pointerUp();
            desk.step();
            hidden = !fig.marks()[0]->visible();
        }
        CHECK(hidden);
        CHECK(fig.marks()[1]->visible());
        desk.dump("hidden");
    }
}

TEST_CASE("tied axes move together, and three dimensions turn") {

    Figure fig;
    fig.line({0, 10}, {0, 1});
    fig(1, 0).line({0, 10}, {5, 9});
    fig.linkX();
    Desk desk(fig);
    desk.doc.pointerMove({400, 120});
    desk.doc.wheel({0, 3});
    desk.step(90);
    CHECK(span(fig.xLimits()) < 8);
    CHECK(fig(1, 0).xLimits().first == Approx(fig.xLimits().first));
    CHECK(fig(1, 0).xLimits().second == Approx(fig.xLimits().second));

    Figure space;
    space.surface(Grid([](double x, double y) { return x * y; }, {-1, 1}, {-1, 1}, 20, 20));
    const auto before = Picture(space).rgba;
    Desk turn(space);
    turn.doc.pointerMove({300, 250});
    turn.doc.pointerDown();
    turn.doc.pointerMove({420, 280});
    turn.step();
    turn.doc.pointerUp();
    turn.dump("turned");
    CHECK(Picture(space).rgba != before);
}

TEST_CASE("three dimensions as meshes look the way their faces do") {

    Figure fig;
    CHECK_THROWS_AS(fig.object(), std::invalid_argument);
    fig.surface(Grid([](double x, double y) { return std::sin(x) + y; }, {0, 3}, {0, 3}, 20, 20));
    fig.line3({0, 1, 2}, {0, 2, 1}, {0, 1, 4});
    fig.scatter3({1, 2}, {1, 2}, {1, 2});

    const auto object = fig.object();
    REQUIRE(object->children.size() == 3);
    size_t checked = 0;
    object->traverseType<Mesh>([&](Mesh& mesh) {
        if (dynamic_cast<InstancedMesh*>(&mesh)) return;// the balls are threepp's
        const auto geometry = mesh.geometry();
        const auto* position = geometry->getAttribute<float>("position");
        const auto* normal = geometry->getAttribute<float>("normal");
        const auto* index = geometry->getIndex();
        for (int i = 0; i + 2 < index->count(); i += 3) {
            Vector3 p[3], n;
            for (int k = 0; k < 3; ++k) position->setFromBufferAttribute(p[k], index->getX(i + k));
            normal->setFromBufferAttribute(n, index->getX(i));
            Vector3 face;
            face.crossVectors(p[1].sub(p[0]), p[2].sub(p[0]));
            if (face.length() > 1e-9f) CHECK(face.dot(n) > 0);
            ++checked;
        }
    });
    CHECK(checked > 700);

    Box3 box;
    box.setFromObject(*object);
    CHECK(box.min().x >= -0.55f);
    CHECK(box.max().x <= 0.55f);
    CHECK(box.min().y >= -0.05f);
}
