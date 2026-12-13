
#include "threepp/objects/TextOverlay.hpp"

#include "threepp/loaders/FontLoader.hpp"
#include "threepp/scenes/Scene.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cmath>

using namespace threepp;

namespace {

    // A label's box in a window of the given size, y up.
    struct Box {
        double left, bottom, right, top;
    };

    Box boxOf(const TextSprite& label, double width, double height) {
        const double left = label.screenAnchor.x * width + label.position.x - label.center.x * label.scale.x;
        const double bottom = label.screenAnchor.y * height + label.position.y - label.center.y * label.scale.y;
        return {left, bottom, left + label.scale.x, bottom + label.scale.y};
    }

    bool whole(double v) { return v == std::round(v); }

}// namespace

TEST_CASE("TextOverlay puts text at the window's edges and middle, on whole pixels") {

    const auto overlay = TextOverlay::create({}, 1.f);
    overlay->margin = 10;
    const double w = 640, h = 360;

    using Place = TextOverlay::Place;
    for (int i = 0; i < 9; ++i) {
        INFO("place " << i);
        const auto label = overlay->addText("Speed 12", static_cast<Place>(i), 21);
        const auto box = boxOf(*label, w, h);

        CHECK(box.top - box.bottom == 21);
        for (const double edge : {box.left, box.bottom, box.right, box.top}) CHECK(whole(edge));

        if (i % 3 == 0) CHECK(box.left == 10);
        if (i % 3 == 1) CHECK(std::abs(box.left + box.right - w) <= 1);
        if (i % 3 == 2) CHECK(box.right == w - 10);
        if (i / 3 == 0) CHECK(box.top == h - 10);
        if (i / 3 == 1) CHECK(std::abs(box.bottom + box.top - h) <= 1);
        if (i / 3 == 2) CHECK(box.bottom == 10);
    }
}

TEST_CASE("TextOverlay stacks the labels of a place in the order added") {

    const auto scene = Scene::create();
    const auto overlay = TextOverlay::create({}, 1.f);
    scene->add(overlay);

    for (const auto place : {TextOverlay::Place::TopLeft, TextOverlay::Place::Right, TextOverlay::Place::BottomRight}) {
        const auto first = overlay->addText("first", place, 20);
        const auto second = overlay->addText("second line", place, 30);
        const auto third = overlay->addText("third", place, 20);
        const auto top = [](const TextSprite& label) { return boxOf(label, 640, 360).top; };

        scene->updateMatrixWorld();
        CHECK(top(*first) - top(*second) == 20);
        CHECK(top(*second) - top(*third) == 30);

        // A hidden label, and one taken away, leave no gap. Nor does new text
        // at the right edge move off it.
        const double right = boxOf(*third, 640, 360).right;
        second->visible = false;
        third->setText("a longer third");
        scene->updateMatrixWorld();
        CHECK(top(*first) - top(*third) == 20);
        if (place != TextOverlay::Place::TopLeft) CHECK(boxOf(*third, 640, 360).right == right);

        overlay->remove(*first);
        scene->updateMatrixWorld();
        CHECK(top(*third) - boxOf(*third, 640, 360).bottom == 20);
    }
}

TEST_CASE("TextOverlay scales its sizes, and a clone is one of its own") {

    const auto overlay = TextOverlay::create(FontLoader().defaultFont(), 2.f);
    overlay->margin = 5;
    const auto label = overlay->addText("one", TextOverlay::Place::TopRight, 20);
    overlay->updateMatrixWorld();
    CHECK(label->scale.y == 40);
    CHECK(boxOf(*label, 640, 360).right == 630);

    const auto clone = overlay->clone<TextOverlay>();
    REQUIRE(clone);
    REQUIRE(clone->children.size() == 1);
    CHECK(clone->pixelScale() == 2.f);
    const auto copy = dynamic_cast<TextSprite*>(clone->children.front());
    REQUIRE(copy);
    CHECK(copy->screenSpace);
    copy->setText("a longer one");
    clone->updateMatrixWorld();
    CHECK(boxOf(*copy, 640, 360).right == 630);
    CHECK(label->getText() == "one");
}
