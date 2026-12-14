
#include "threepp/objects/Plot.hpp"

#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/TextSprite.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace threepp;

namespace {

    struct Drawn {
        size_t vertices = 0;
        bool finite = true;
        float minX = std::numeric_limits<float>::max(), maxX = -std::numeric_limits<float>::max();
        float minY = std::numeric_limits<float>::max(), maxY = -std::numeric_limits<float>::max();
    };

    // The vertices a plot's meshes draw.
    Drawn drawnBy(Object3D& plot) {
        Drawn drawn;
        plot.traverseVisible([&](Object3D& o) {
            const auto mesh = dynamic_cast<Mesh*>(&o);
            if (!mesh) return;
            const auto position = mesh->geometry()->getAttribute<float>("position");
            const int count = std::min<int>(position->count(), mesh->geometry()->drawRange.count);
            for (int i = 0; i < count; ++i) {
                const float x = position->getX(i), y = position->getY(i);
                drawn.finite = drawn.finite && std::isfinite(x) && std::isfinite(y);
                drawn.minX = std::min(drawn.minX, x);
                drawn.maxX = std::max(drawn.maxX, x);
                drawn.minY = std::min(drawn.minY, y);
                drawn.maxY = std::max(drawn.maxY, y);
            }
            drawn.vertices += count;
        });
        return drawn;
    }

    std::vector<std::string> textsOf(Object3D& plot) {
        std::vector<std::string> texts;
        plot.traverseVisible([&](Object3D& o) {
            if (const auto text = dynamic_cast<TextSprite*>(&o)) texts.push_back(text->getText());
        });
        return texts;
    }

    bool contains(const std::vector<std::string>& texts, const std::string& text) {
        return std::find(texts.begin(), texts.end(), text) != texts.end();
    }

}// namespace

TEST_CASE("Plot: automatic ranges end on ticks") {

    auto plot = Plot::create({.title = "title"});
    plot->addSeries("a")->set(std::vector<double>{0, 1, 2}, std::vector<double>{0.03, 0.5, 0.97});
    plot->update();

    CHECK(plot->xLimits().first == Catch::Approx(0));
    CHECK(plot->xLimits().second == Catch::Approx(2));
    CHECK(plot->yLimits().first == Catch::Approx(0));
    CHECK(plot->yLimits().second == Catch::Approx(1));

    const auto texts = textsOf(*plot);
    CHECK(contains(texts, "title"));
    CHECK(contains(texts, "0.0"));
    CHECK(contains(texts, "1.0"));
    // One series under a title needs no legend.
    CHECK_FALSE(contains(texts, "a"));
}

TEST_CASE("Plot: both ends of an automatic y range carry a tick") {

    // Amplitudes and heights that put range / intervals just above a nice step.
    for (const double amplitude : {0.054, 0.546, 1.15, 2.7, 33.0, 546.0}) {
        for (const float height : {200.f, 240.f, 260.f, 300.f, 420.f}) {
            auto plot = Plot::create({.height = height});
            plot->addSeries()->set(std::vector<double>{-amplitude, amplitude});
            plot->update();

            const auto [low, high] = plot->yLimits();
            bool atLow = false, atHigh = false;
            for (const auto& text : textsOf(*plot)) {
                const double value = std::stod(text);
                atLow = atLow || std::abs(value - low) < 1e-9 * (high - low);
                atHigh = atHigh || std::abs(value - high) < 1e-9 * (high - low);
            }
            INFO("amplitude " << amplitude << ", height " << height << ", range " << low << " to " << high);
            CHECK(atLow);
            CHECK(atHigh);
        }
    }
}

TEST_CASE("Plot: an automatic y range stays close to the data") {

    for (const double amplitude : {0.054, 0.546, 1.0, 1.15, 33.0, 546.0}) {
        auto plot = Plot::create();
        plot->addSeries()->set(std::vector<double>{-amplitude, amplitude});
        plot->update();
        INFO("amplitude " << amplitude << ", top " << plot->yLimits().second);
        CHECK(plot->yLimits().second >= amplitude);
        CHECK(plot->yLimits().second <= 1.55 * amplitude);
    }
}

TEST_CASE("Plot: a window keeps the last stretch of x") {

    auto plot = Plot::create({.window = 10, .legendValues = true});
    const auto series = plot->addSeries("s");

    for (int t = 0; t <= 4; ++t) series->add(t, t);
    plot->update();
    CHECK(plot->xLimits().first == Catch::Approx(0));// filling from the left
    CHECK(plot->xLimits().second == Catch::Approx(10));

    for (int t = 5; t <= 100; ++t) series->add(t, t);
    plot->update();
    CHECK(plot->xLimits().first == Catch::Approx(90));
    CHECK(plot->xLimits().second == Catch::Approx(100));
    CHECK(series->size() == 11);
    CHECK(contains(textsOf(*plot), "s"));
    CHECK(contains(textsOf(*plot), "100.0"));

    series->add(0, 1);// a clock that was reset
    CHECK(series->size() == 1);
}

TEST_CASE("Plot: a live legend value is read every hundredth of the window") {

    auto plot = Plot::create({.window = 10, .legendValues = true});
    const auto series = plot->addSeries("s");
    series->add(0, 1);
    plot->update();
    CHECK(contains(textsOf(*plot), "1.0"));

    series->add(0.05, 7);
    plot->update();
    CHECK(contains(textsOf(*plot), "1.0"));

    series->add(0.2, 7);
    plot->update();
    CHECK(contains(textsOf(*plot), "7.0"));
}

TEST_CASE("Plot: x tick labels can be left out") {

    auto plot = Plot::create({.xTickLabels = false});
    plot->addSeries()->set(std::vector<double>{0, 1000}, std::vector<double>{0, 1});
    plot->update();

    // Only the y axis is numbered: x runs to 1000, y stays near 1.
    for (const auto& text : textsOf(*plot)) CHECK(std::stod(text) < 2);
}

TEST_CASE("Plot: ticks that lie close together at large numbers are told apart") {

    auto plot = Plot::create();
    plot->addSeries()->set(std::vector<double>{1.7657e9, 1.7657e9 + 60}, std::vector<double>{2.00001e7, 2.00003e7});
    plot->update();

    auto texts = textsOf(*plot);
    CHECK(contains(texts, "1765700020"));// 20 seconds apart
    CHECK(contains(texts, "20000200"));
    std::sort(texts.begin(), texts.end());
    CHECK(std::adjacent_find(texts.begin(), texts.end()) == texts.end());

    // What four digits tell apart has no more of them.
    auto wide = Plot::create();
    wide->addSeries()->set(std::vector<double>{0, 1}, std::vector<double>{1e7, 4e7});
    wide->update();
    CHECK(contains(textsOf(*wide), "2e+07"));
}

TEST_CASE("Plot: fixed ranges") {

    auto plot = Plot::create();
    plot->addSeries()->set(std::vector<float>{1, 2, 3});
    plot->setXLimits(-5, 5);
    plot->setYLimits(-1, 1);
    plot->update();
    CHECK(plot->xLimits() == std::pair<double, double>{-5, 5});
    CHECK(plot->yLimits() == std::pair<double, double>{-1, 1});

    CHECK_THROWS_AS(plot->setYLimits(1, 1), std::invalid_argument);
    CHECK_THROWS_AS(plot->setXLimits(2, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);

    plot->autoXLimits();
    plot->autoYLimits();
    plot->update();
    CHECK(plot->xLimits().second == Catch::Approx(2));
}

TEST_CASE("Plot: the drawing stays finite and inside its box") {

    auto plot = Plot::create({.title = "t", .xLabel = "x", .yLabel = "y", .width = 300, .height = 200});
    const auto a = plot->addSeries("a");
    const auto b = plot->addSeries("b");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    a->set(std::vector<double>{0, 1, 2, 3, 4, 5}, std::vector<double>{0, nan, 1e12, -inf, -1e12, 0.5});
    b->add(2, 0);
    plot->setYLimits(-1, 1);
    plot->update();

    const auto drawn = drawnBy(*plot);
    CHECK(drawn.vertices > 0);
    CHECK(drawn.finite);
    // A line along an edge reaches half its width past it, still inside the box.
    CHECK(drawn.minX >= 0);
    CHECK(drawn.minY >= 0);
    CHECK(drawn.maxX <= plot->width());
    CHECK(drawn.maxY <= plot->height());
}

TEST_CASE("Plot: more samples than pixels are reduced to the extremes of each column") {

    auto plot = Plot::create({.width = 300, .height = 200});
    const auto series = plot->addSeries();
    std::vector<float> ys(200000);
    for (size_t i = 0; i < ys.size(); ++i) ys[i] = i == 123457 ? 50.f : std::sin(static_cast<float>(i) * 0.01f);
    series->set(ys);
    plot->update();

    CHECK(plot->yLimits().second >= 50);// the lone spike is kept
    CHECK(drawnBy(*plot).vertices < 100000);
}

TEST_CASE("Plot: a box too small for its text draws no data") {

    auto plot = Plot::create({.width = 20, .height = 20});
    plot->addSeries("a")->set(std::vector<float>{1, 2, 3});
    plot->update();
    CHECK(drawnBy(*plot).finite);
}

TEST_CASE("Plot: a clone has its own samples") {

    auto plot = Plot::create({.title = "t"});
    plot->addSeries("a", Color(0xff0000))->set(std::vector<float>{1, 2, 3});
    plot->update();

    const auto copy = plot->clone<Plot>();
    REQUIRE(copy);
    REQUIRE(copy->series().size() == 1);
    CHECK(copy->series().front()->size() == 3);
    CHECK(copy->series().front() != plot->series().front());
    CHECK(copy->children.size() == plot->children.size());

    copy->series().front()->add(3, 4);
    CHECK(plot->series().front()->size() == 3);
}

TEST_CASE("TextSprite: raster rows set the glyph atlas") {

    const auto font = FontLoader().defaultFont();
    auto text = TextSprite::create(font, 17.f, TextBox::Line);
    text->setRasterRows(17);
    text->setText("Ag 12");

    const auto& image = text->materialAs<SpriteMaterial>()->map->image();
    CHECK(image.height() == 17);
    CHECK(text->scale.y == Catch::Approx(17));
    CHECK(text->scale.x == Catch::Approx(static_cast<float>(image.width())));

    text->setRasterRows(0);
    CHECK(text->materialAs<SpriteMaterial>()->map->image().height() > 17);
}
