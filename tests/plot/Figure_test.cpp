#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/plot/plot.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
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

    // A bare figure, and what is at a place in its axes.
    struct Bare: Picture {
        Range xs, ys;

        explicit Bare(Figure& figure): Picture((static_cast<void>(figure.bare()), figure)), xs(figure.xLimits()), ys(figure.yLimits()) {}

        [[nodiscard]] std::array<int, 3> under(double x, double y) const {
            const double edge = 13 * 1.15;
            const int i = static_cast<int>(edge + (x - xs.first) / (xs.second - xs.first) * (w - 2 * edge)), j = static_cast<int>(h - edge - (y - ys.first) / (ys.second - ys.first) * (h - 2 * edge));
            return i >= 0 && i < w && j >= 0 && j < h ? at(i, j) : std::array{-1, -1, -1};
        }
    };

    constexpr std::array<int, 3> rgb(std::uint32_t c) { return {static_cast<int>(c >> 16 & 255), static_cast<int>(c >> 8 & 255), static_cast<int>(c & 255)}; }
    constexpr auto kGround = rgb(0x191919);

    // Pixels that have a colour, which nothing but the data of these figures has.
    int coloured(const Picture& p) {
        int n = 0;
        for (size_t i = 0; i < p.rgba.size(); i += 4) n += std::max({p.rgba[i], p.rgba[i + 1], p.rgba[i + 2]}) - std::min({p.rgba[i], p.rgba[i + 1], p.rgba[i + 2]}) > 40;
        return n;
    }

    int unlike(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
        REQUIRE(a.size() == b.size());
        int n = 0;
        for (size_t i = 0; i < a.size(); i += 4) n += std::max({std::abs(a[i] - b[i]), std::abs(a[i + 1] - b[i + 1]), std::abs(a[i + 2] - b[i + 2])}) > 20;
        return n;
    }

    // What a view shows with the pointer there.
    std::vector<unsigned char> shown(Desk& desk, const Vector2& pointer) {
        desk.doc.pointerMove(pointer);
        desk.step();
        std::vector<unsigned char> rgba(800 * 500 * 4, 255);
        desk.doc.update(0.f).rasterize(rgba, 800, 500);
        return rgba;
    }

    const Grid kHill([](double x, double y) { return std::exp(-x * x - y * y); }, {-2, 2}, {-2, 2}, 21, 21);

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

TEST_CASE("a line stays where it is however closely it is looked at") {

    // Two samples far outside of what is shown.
    Figure fig({.width = 400, .height = 300});
    fig.line({0, 1000}, {0, 500}, {.width = 4});
    fig.xLimits(0, 10).yLimits(0, 10);
    const Bare p(fig);
    CHECK(p.under(8, 4) == rgb(kFirst));
    CHECK(p.under(8, 8) == kGround);

    Figure area({.width = 400, .height = 300});
    area.band({0, 1000}, {0, 0}, {0, 500}, {.opacity = 1});
    area.xLimits(0, 10).yLimits(0, 10);
    const Bare q(area);
    CHECK(q.under(8, 3) == rgb(kFirst));
    CHECK(q.under(8, 5) == kGround);

    // A sample between two gaps is a dot.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Figure dots({.width = 400, .height = 300});
    dots.line({0, 1, 2}, {1, nan, 3});
    CHECK(Bare(dots).count(kFirst) > 5);
}

TEST_CASE("bars and boxes stand at their names") {

    Figure fig({.width = 400, .height = 300});
    fig.bars({"a", "b"}, {10, 1});
    fig.bars({"b", "a", "c"}, {1, 10, 5});
    const Bare p(fig);
    CHECK(p.xs == Range{-0.5, 2.5});
    CHECK(p.under(0.18, 9) == rgb(kSecond));
    CHECK(p.under(1.18, 5) == kGround);
    CHECK(p.under(2.18, 4) == rgb(kSecond));

    // One name twice is two places.
    Figure twice;
    twice.bars({"a", "a"}, {1, 2});
    Picture{twice};
    CHECK(twice.xLimits() == Range{-0.5, 1.5});

    // What goes from somewhere has its error at its end.
    Figure ranges;
    ranges.bars({"a"}, {5}, {.from = {3}, .errors = {0.5}});
    Picture{ranges};
    CHECK(ranges.yLimits().second < 6);

    CHECK_THROWS_AS(fig.pie({"a", "b"}, {3, -1}), std::invalid_argument);
}

TEST_CASE("a histogram counts what lies on the edges of its bins") {

    // 0.0, 0.1, 0.2 ... two to a bin of 0.2, ten times over.
    std::vector<double> samples;
    for (int i = 0; i < 1000; ++i) samples.push_back((i % 100) / 10.);
    Figure fig;
    fig.histogram(samples, {.bins = 50, .range = Range{0, 10}});
    Picture{fig};
    CHECK(fig.yLimits().second == 20);

    // One that is far off leaves the others in the first bin.
    samples.push_back(1e12);
    Figure far;
    far.histogram(samples);
    Picture{far};
    CHECK(far.yLimits().second == 1000);
}

TEST_CASE("no sample is left out of the limits") {

    const double nan = std::numeric_limits<double>::quiet_NaN();
    Figure fig;
    fig.errorBars({1, 2, 3}, {4, 5, 9}, {0.3, 0.2, nan});
    Picture{fig};
    CHECK(fig.yLimits().second >= 9);

    // What is drawn down to zero begins on a logarithm where there is something.
    Figure logs;
    logs.yLog().errorBars({1, 2}, {1, 10}, {2, 1});
    logs(0, 1).xLog().histogram({0.5, 1, 2, 4, 8, 16, 100});
    logs(0, 2).xLog().heatmap(Grid(11, 2, Values::linspace(0, 1, 22), Range{0, 100}), {.smooth = true});
    logs(1, 0).yLog().spectrogram(Values::linspace(0, 4000, 4000).map([](double v) { return std::sin(v); }), 1000);
    logs(1, 1).yLog().yLimits(0, 0.01).line({1, 2}, {1e-5, 5e-3});
    Picture{logs};
    CHECK(logs.yLimits().first < 1);
    CHECK(logs(0, 1).xLimits().first <= 0.5);
    CHECK(logs(0, 2).xLimits() == Range{10, 100});
    CHECK(logs(1, 0).yLimits().first < 20);
    CHECK(logs(1, 1).yLimits().first < 1.0e-5);
    CHECK(logs(1, 1).yLimits().second == 0.01);

    // Zero has no place on it, and no bar.
    Figure zero({.width = 400, .height = 300});
    zero.yLog().bars({"a", "b"}, {100, 0});
    const Bare p(zero);
    CHECK(p.under(0, 60) == rgb(kFirst));
    CHECK(p.at(p.w * 3 / 4, p.h - 11) == kGround);

    // What is below zero is stacked downwards.
    Figure stack({.width = 400, .height = 300});
    stack.stack({0, 1}, {{10, 10}, {-5, -5}}, {.opacity = 1});
    const Bare q(stack);
    CHECK(q.ys.first <= -5);
    CHECK(q.ys.second >= 10);
    CHECK(q.under(0.5, 8) == rgb(kFirst));
    CHECK(q.under(0.5, -3) == rgb(kSecond));
}

TEST_CASE("contours at given levels") {

    const Grid z([](double x, double) { return x; }, {0, 1}, {0, 1}, 20, 20);
    Figure one({.width = 400, .height = 300});
    one.contour(z, {.at = {0.5}, .color = 0xffffff, .width = 4});
    const Bare p(one);
    CHECK(p.under(0.5, 0.5) == rgb(0xffffff));
    CHECK(p.under(0.7, 0.5) == kGround);

    Figure some({.width = 400, .height = 300});
    some.contour(z, {.at = {1, 0.5, 0.75}, .lines = false, .bar = false});
    const Bare q(some);
    CHECK(q.under(0.2, 0.5) == kGround);
    CHECK(q.under(0.6, 0.5) != kGround);
    CHECK(q.under(0.6, 0.5) != q.under(0.9, 0.5));
}

TEST_CASE("arrows in a row are seen, and one alone") {

    Figure one, row;
    one.arrows({0}, {0}, {1}, {1});
    row.arrows({0, 1, 2, 3}, {0, 0, 0, 0}, {1, 1, 1, 1}, {1, 0, 1, 0});
    CHECK(Picture(one).count(kFirst, 40) > 40);
    CHECK(Picture(row).count(kFirst, 40) > 400);
}

TEST_CASE("numbers at an axis can be told apart") {

    // Where the plot begins says how long they are.
    const auto left = [](double lo, double hi) {
        Figure fig;
        fig.line({0, 1}, {lo, hi});
        const Picture p(fig);
        for (int x = 0; x < p.w; ++x) {
            int n = 0;
            for (int y = 100; y < 400; ++y) n += p.at(x, y) != kGround;
            if (n > 280) return x;
        }
        return p.w;
    };
    // A metre of latitude takes a decimal more than ten.
    CHECK(left(63.4305120, 63.4305200) > left(63.43051, 63.43059));

    // Digits below the line are those of _{}.
    Figure sign({.title = "CO\xE2\x82\x82"}), markup({.title = "CO_{2}"});
    const bool alike = Picture(sign).rgba == Picture(markup).rgba;
    CHECK(alike);
}

TEST_CASE("a large picture has its fields") {

    Figure fig({.width = 1600, .height = 60});
    fig.heatmap(Grid(2, 1, {1, 1}), {.bar = false});
    const Picture p(fig, 6);
    size_t colored = 0;
    for (size_t i = 0; i < p.rgba.size(); i += 4) colored += std::abs(p.rgba[i] - p.rgba[i + 1]) > 20;
    CHECK(colored > p.rgba.size() / 20);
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
    // What is said of a file that cannot be written is UTF-8, as all text.
    const auto taken = folder / u8"\u00f8.pdf";
    std::filesystem::create_directories(taken);
    try {
        fig.save(taken);
        FAIL("a folder was written to");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()).find("\xC3\xB8.pdf") != std::string::npos);
    }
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

    // Limits that the program sets are those of both, and take the place of the mouse's.
    fig.xLimits(2, 5);
    desk.step();
    CHECK(fig.xLimits() == Range{2, 5});
    CHECK(fig(1, 0).xLimits() == Range{2, 5});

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
    CHECK(space.xLimits() == Range{-1, 1});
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

TEST_CASE("points in space over a logarithm") {

    Figure fig({.width = 400, .height = 300});
    fig.scatter3({1, 10, 100, 1000}, {1, 2, 3, 4}, {1, 2, 3, 4});
    fig.xLog();
    CHECK(coloured(Picture(fig)) > 50);
    CHECK(fig.xLimits().first > 0.5);
    CHECK(fig.xLimits().first < 1);
    CHECK(fig.xLimits().second > 1000);
    CHECK(fig.xLimits().second < 2000);

    // Limits from zero, and data from zero.
    fig.xLimits(0, 1000);
    CHECK(coloured(Picture(fig)) > 50);
    Figure field({.width = 400, .height = 300});
    field.surface(Grid([](double x, double) { return x; }, {0, 1000}, {0, 1}, 11, 11));
    field.xLog();
    (void) Picture(field);
    CHECK(field.xLimits().first == Approx(100));
    CHECK(field.xLimits().second == Approx(1000));
}

TEST_CASE("what is missing from a surface is a hole, and its grid keeps its size") {

    const auto picture = [](Grid values) {
        Figure fig({.width = 400, .height = 300});
        fig.surface(kHill, {.values = std::move(values), .bar = false});
        return coloured(Picture(fig));
    };
    Grid half = kHill;
    for (int j = 0; j < half.rows; ++j) {
        for (int i = 11; i < half.cols; ++i) half.z[static_cast<size_t>(j) * half.cols + i] = std::numeric_limits<double>::quiet_NaN();
    }
    const int whole = picture(kHill), left = picture(half);
    CHECK(left > 0.3 * whole);
    CHECK(left < 0.7 * whole);

    const Grid large([](double x, double y) { return x * y; }, {0, 1}, {0, 1}, 30, 30), X([](double x, double) { return x; }, {0, 1}, {0, 1}, 21, 21);
    Figure fig;
    const auto valued = fig.surface(kHill, {.values = X}), shaped = fig.surface(X, X, kHill), plain = fig.surface(kHill);
    CHECK_THROWS_AS(valued->set(large), std::invalid_argument);
    CHECK_THROWS_AS(shaped->set(large), std::invalid_argument);
    CHECK_THROWS_AS(fig.surface(X, X, kHill, {.values = large}), std::invalid_argument);
    CHECK_NOTHROW(plain->set(large));
    CHECK_THROWS_AS(plain->set(Grid(5, 1, {1, 2, 3, 4, 5})), std::invalid_argument);
}

TEST_CASE("a plot in space is drawn anew when it has changed") {

    const auto wave = [](Figure& fig, int k) {
        fig.surface(Grid([k](double x, double y) { return std::sin(1.5 * x + k) * std::cos(y); }, {-2, 2}, {-2, 2}, 30, 30), {.range = Range{-1, 1}});
        fig.zLimits(-1.2, 1.2);
    };
    Figure live({.width = 400, .height = 300});
    for (int k = 0; k < 4; ++k) {
        live.clear();
        wave(live, k);
        Figure once({.width = 400, .height = 300});
        wave(once, k);
        CHECK(Picture(live).rgba == Picture(once).rgba);
    }

    // Another colour for the second of two lines.
    const auto lines = [](const Theme& theme) {
        Figure fig({.width = 400, .height = 300, .theme = theme});
        fig.line3({0, 1}, {0, 1}, {0, 1});
        fig.line3({0, 1}, {1, 0}, {0, 1});
        return fig;
    };
    Theme other = Theme::dark();
    other.series[1] = ui::Rgba::hex(0x00ff00);
    Figure fig = lines(Theme::dark());
    (void) Picture(fig);
    fig.theme(other);
    CHECK(Picture(fig).rgba == Picture(lines(other)).rgba);
}

TEST_CASE("limits cut what is in space") {

    const auto box = [](Figure& fig) {
        Box3 b;
        b.setFromObject(*fig.object());
        return b;
    };
    const Grid ramp([](double x, double y) { return x + y; }, {0, 1}, {0, 1}, 9, 9);

    SECTION("a surface, with a side where it is cut") {
        for (const bool solid : {false, true}) {
            Figure fig;
            fig.surface(ramp, {.solid = solid});
            fig.xLimits(0, 0.55).zLimits(0, 1);
            const Box3 b = box(fig);
            CHECK(b.max().x == Approx(0.5).margin(0.01));
            CHECK(b.max().y <= 0.63f);
            // Corners low on the side at the limit of x.
            int low = 0;
            fig.object()->traverseType<Mesh>([&](Mesh& mesh) {
                const auto* position = mesh.geometry()->getAttribute<float>("position");
                for (int i = 0; i < position->count(); ++i) low += position->getX(i) > 0.49f && position->getY(i) < 0.01f;
            });
            CHECK((low > 0) == solid);
        }
    }
    SECTION("points, a line and bars") {
        Figure fig;
        fig.line3({0, 10}, {0, 10}, {0, 10});
        fig.scatter3({2, 8}, {2, 8}, {2, 8});
        fig.bars3(Grid(2, 2, {1, 2, 3, 9}, Range{1, 2}, Range{1, 2}));
        fig.xLimits(0, 5).yLimits(0, 5).zLimits(0, 5);
        const Box3 b = box(fig);
        for (const float v : {b.min().x, b.min().z}) CHECK(v >= -0.52f);
        for (const float v : {b.max().x, b.max().z}) CHECK(v <= 0.52f);
        CHECK(b.max().y <= 0.65f);
    }
}

TEST_CASE("a plot in space is upright and there, in a small cell and in a large file") {

    Figure small({.width = 100, .height = 120});
    small.scatter3({0}, {0}, {1}, {.color = 0xff0000});
    small.scatter3({0}, {0}, {0}, {.color = 0x0000ff});
    const Picture p(small, 2);
    double red = 0, blue = 0, reds = 0, blues = 0;
    for (int y = 0; y < p.h; ++y) {
        for (int x = 0; x < p.w; ++x) {
            const auto c = p.at(x, y);
            if (c[0] > c[2] + 60) red += y, ++reds;
            if (c[2] > c[0] + 60) blue += y, ++blues;
        }
    }
    REQUIRE(reds > 0);
    REQUIRE(blues > 0);
    CHECK(red / reds < blue / blues);

    Figure poster({.width = 4200, .height = 200});
    poster.scatter3({0, 1}, {0, 0}, {0, 0}, {.color = 0xff0000});
    poster.view(-90, 0).proportions(1, 0.01, 0.01);
    CHECK(poster.svg().find("<image") != std::string::npos);
}

TEST_CASE("what is seen through, and from where") {

    const auto sheets = [](bool upperFirst) {
        Figure fig({.width = 400, .height = 300});
        for (const bool upper : {upperFirst, !upperFirst}) {
            const double z = upper ? 1 : 0;
            fig.surface(Grid(2, 2, {z, z, z, z}), {.color = upper ? 0xff0000 : 0x0000ff, .lines = 0, .opacity = 0.7f});
        }
        fig.view(-55, 60);
        return Picture(fig).rgba;
    };
    CHECK(sheets(true) == sheets(false));

    const auto cloud = [](float opacity, bool line) {
        Figure fig({.width = 400, .height = 300});
        if (line) fig.line3({0, 1}, {0, 1}, {0, 1}, {.color = 0xff0000, .width = 20, .opacity = opacity});
        else fig.scatter3({0, 1}, {0, 1}, {0, 1}, {.color = 0xff0000, .size = 40, .opacity = opacity});
        const Picture p(fig);
        int strongest = 0;
        for (size_t i = 0; i < p.rgba.size(); i += 4) strongest = std::max(strongest, p.rgba[i] - p.rgba[i + 2]);
        return strongest;
    };
    for (const bool line : {false, true}) {
        CHECK(cloud(1, line) > 150);
        CHECK(cloud(0.2f, line) < 130);
        CHECK(cloud(0.2f, line) > 10);
    }

    // A floor in the shape of the data.
    Figure wide;
    wide.surface(Grid([](double x, double y) { return x + y; }, {0, 100}, {0, 10}, 9, 9));
    wide.equal();
    Box3 box;
    box.setFromObject(*wide.object());
    CHECK(box.max().x - box.min().x == Approx(1).margin(0.001));
    CHECK(box.max().z - box.min().z == Approx(0.1).margin(0.001));

    // Columns that run down give the same surface.
    const auto hill = [](bool down) {
        Grid z([](double x, double y) { return std::sin(x) + std::cos(0.7 * y); }, {0, 10}, {0, 10}, 41, 41);
        if (down) {
            for (int j = 0; j < z.rows; ++j) std::reverse(z.z.begin() + j * z.cols, z.z.begin() + (j + 1) * z.cols);
            std::swap(z.x.first, z.x.second);
        }
        Figure fig;
        fig.surface(z, {.lines = 0});
        return Picture(fig).rgba;
    };
    CHECK(unlike(hill(true), hill(false)) < 50);

    // Level with the floor it is still below.
    const auto side = [](double elevation) {
        Figure fig({.width = 400, .height = 300});
        fig.line3({0, 1, 2}, {0, 0, 0}, {0, 1, 0});
        fig.view(-90, elevation);
        return Picture(fig).rgba;
    };
    CHECK(unlike(side(0), side(0.01)) < 100);
}

TEST_CASE("pointing at a plot in space") {

    const Vector2 away{795, 495};

    SECTION("a bar is read anywhere on it") {
        Figure fig;
        fig.bars3(Grid(1, 1, {3}));
        Desk desk(fig);
        const auto without = shown(desk, away);
        for (const Vector2& at : {Vector2(400, 250), Vector2(380, 300), Vector2(440, 280)}) CHECK(unlike(shown(desk, at), without) > 1000);
    }
    SECTION("and a coarse surface between its points") {
        Figure fig;
        fig.surface(Grid(2, 2, {0, 0, 0, 0}), {.color = 0xff0000});
        Desk desk(fig);
        const auto without = shown(desk, away);
        for (const Vector2& at : {Vector2(400, 250), Vector2(370, 240), Vector2(430, 260)}) CHECK(unlike(shown(desk, at), without) > 1000);
    }
    SECTION("a name in the legend brings its line forward") {
        Figure fig;
        fig.line3({0, 1}, {0, 1}, {0, 1}, {.label = "one", .width = 12});
        fig.line3({0, 1}, {1, 0}, {0, 1}, {.label = "two", .width = 12});
        Desk desk(fig);
        const auto without = shown(desk, away);
        bool found = false;
        for (float y = 16; y < 60 && !found; y += 4) found = unlike(shown(desk, Vector2(45.f, y)), without) > 500;
        CHECK(found);
        CHECK(unlike(shown(desk, away), without) == 0);
    }
}

TEST_CASE("the data of a figure is copied, and limits that are set win over the mouse") {

    const auto copied = [](const Figure& fig) {
        Desk desk(fig);
        desk.doc.setClipboard("before");
        desk.doc.pointerMove({400, 250});
        desk.doc.pointerDown(1);
        desk.doc.pointerUp(1);
        desk.step(3);
        REQUIRE(desk.doc.popup());
        Vector2 at;
        for (const auto& c : desk.doc.popup()->children()) {
            if (c->text() == "Copy the data") at = c->bounds().center();
        }
        desk.doc.pointerMove(at);
        desk.doc.pointerDown();
        desk.doc.pointerUp();
        return desk.doc.clipboard();
    };
    Figure bars;
    bars.bars({"fjord", "harbour"}, {2.5, 1.5});
    CHECK(copied(bars) == "x\ty\nfjord\t2.5\nharbour\t1.5\n\n");
    Figure points;
    points.scatter3({1, 2}, {3, 4}, {5, 6});
    CHECK(copied(points) == "before");

    Figure fig;
    fig.line({0, 10}, {0, 1});
    Desk desk(fig);
    const Range all = fig.xLimits();
    desk.doc.pointerMove({400, 250});
    desk.doc.wheel({0, 2});
    desk.step(2);
    fig.autoLimits();
    desk.step(60);
    CHECK(fig.xLimits() == all);

    desk.doc.wheel({0, 2});
    desk.step(60);
    CHECK(span(fig.xLimits()) < 0.8 * span(all));
    fig.xLimits(0, 100);
    desk.step(60);
    CHECK(fig.xLimits() == Range{0, 100});
    // A double click goes back to these.
    desk.doc.wheel({0, 2});
    desk.step(60);
    for (int i = 0; i < 2; ++i) {
        desk.doc.pointerDown();
        desk.doc.pointerUp();
    }
    desk.step(120);
    CHECK(fig.xLimits() == Range{0, 100});
}
