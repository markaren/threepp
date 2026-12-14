#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/loaders/SVGLoader.hpp"
#include "threepp/math/Box2.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <string>

using namespace threepp;

namespace {

    std::vector<SVGLoader::SVGData> parse(const std::string& body) {

        SVGLoader loader;
        return loader.parse(R"(<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">)" + body + "</svg>");
    }

    Box2 bounds(const SVGLoader::SVGData& data) {

        Box2 box;
        for (const auto& subPath : data.path.subPaths) {
            for (const auto& p : subPath->getPoints()) box.expandByPoint(p);
        }
        return box;
    }

    bool covers(const SVGLoader::SVGData& data, float x0, float y0, float x1, float y1) {

        const auto box = bounds(data);
        return box.getMin().distanceTo({x0, y0}) < 1e-3f && box.getMax().distanceTo({x1, y1}) < 1e-3f;
    }

}// namespace

TEST_CASE("a moveto that draws nothing makes no stroke") {

    const auto data = parse(R"(<path fill="none" stroke="black" d="M10 10 M20 20 L30 30"/>)");
    REQUIRE(data.size() == 1);

    int strokes = 0;
    for (const auto& subPath : data[0].path.subPaths) {
        if (SVGLoader::pointsToStroke(subPath->getPoints(), data[0].style)) ++strokes;
    }
    CHECK(strokes == 1);
    CHECK_FALSE(SVGLoader::pointsToStroke({}, data[0].style));
}

TEST_CASE("path data that does not start with a moveto draws nothing") {

    const auto data = parse(R"(<path d="L 10 10"/><path d="Z"/><path d="M 1"/><path d="A 1 1 0 0 1 5 5"/>)");

    for (const auto& d : data) {
        CHECK(d.path.subPaths.empty());
        CHECK(SVGLoader::createShapes(d).empty());
    }
}

TEST_CASE("an incomplete coordinate set at the end of a command is ignored") {

    const auto data = parse(R"(<path d="M0 0 L10 0 20"/><path d="M0 0 C0 5 10 5 10 0 20 20"/>)");
    REQUIRE(data.size() == 2);

    CHECK(covers(data[0], 0, 0, 10, 0));
    CHECK(data[1].path.subPaths.at(0)->curves.size() == 1);
}

TEST_CASE("a polygon or polyline without points draws nothing") {

    const auto data = parse(R"(<polygon/><polyline points=""/><polygon points="1"/>)");

    for (const auto& d : data) CHECK(d.path.subPaths.empty());
}

TEST_CASE("a value that cannot be read leaves the inherited one") {

    const auto data = parse(R"(<g fill="red" fill-opacity="0.5" stroke-width="3">
        <rect width="1" height="1" style="fill:inherit; fill-opacity:inherit; stroke-width:thick; stroke-opacity:"/>
    </g>)");
    REQUIRE(data.size() == 1);

    CHECK(data[0].style.fill == "red");
    CHECK(data[0].style.fillOpacity == 0.5f);
    CHECK(data[0].style.strokeWidth == 3.f);
    CHECK(data[0].style.strokeOpacity == 1.f);
}

TEST_CASE("an element that cannot be parsed is skipped and the rest of the file loads") {

    const auto data = parse(R"x(<path d="M 0 0 L 1 # 2"/>
        <g transform="translate(#)"><rect width="1" height="1"/></g>
        <g transform="translate(5, 0)"><rect width="2" height="2"/></g>
        <rect width="3" height="3"/>)x");
    REQUIRE(data.size() == 2);

    CHECK(covers(data[0], 5, 0, 7, 2));
    CHECK(covers(data[1], 0, 0, 3, 3));
}

TEST_CASE("definitions are not painted") {

    const auto data = parse(R"(<rect width="50" height="50" fill="blue"/>
        <defs><rect width="100" height="100"/><g><circle r="5"/></g></defs>
        <clipPath id="c"><rect width="100" height="100"/></clipPath>
        <mask id="m"><rect width="100" height="100"/></mask>
        <symbol id="s"><rect width="100" height="100"/></symbol>
        <marker id="k"><rect width="100" height="100"/></marker>
        <pattern id="p"><rect width="100" height="100"/></pattern>)");

    REQUIRE(data.size() == 1);
    CHECK(data[0].style.fill == "blue");
}

TEST_CASE("what is not displayed is not painted, whatever is in it") {

    const auto data = parse(R"(<style>.off { display: none }</style>
        <rect class="off" width="9" height="9"/>
        <g display="none"><rect width="9" height="9" display="inline"/></g>
        <rect style="display:none" width="9" height="9"/>
        <rect width="1" height="1" display="inline"/>)");
    REQUIRE(data.size() == 1);
    CHECK(covers(data[0], 0, 0, 1, 1));
}

TEST_CASE("the transforms say how much wider a stroke is") {

    const auto data = parse(R"x(<g transform="scale(2)"><rect width="1" height="1" transform="rotate(30) scale(3, 3)"/></g>
        <rect width="1" height="1"/>)x");
    REQUIRE(data.size() == 2);
    CHECK_THAT(data[0].strokeScale, Catch::Matchers::WithinAbs(6.f, 1e-4));
    CHECK(data[1].strokeScale == 1.f);
}

TEST_CASE("a circle is closed, and its stroke has no ends") {

    const auto data = parse(R"(<circle cx="12" cy="12" r="10" stroke-width="2" stroke-linecap="square"/>
        <ellipse cx="12" cy="12" rx="10" ry="7" stroke-width="2" stroke-linecap="square"/>)");
    REQUIRE(data.size() == 2);
    for (const auto& d : data) {
        const auto points = d.path.subPaths.at(0)->getPoints(32);
        CHECK(points.front().equals(points.back()));
        const auto stroke = SVGLoader::pointsToStroke(points, d.style);
        stroke->computeBoundingBox();
        CHECK_THAT(stroke->boundingBox->max().x, Catch::Matchers::WithinAbs(23.f, 0.01));
    }
}

TEST_CASE("a style sheet applies wherever it stands in the document") {

    const auto data = parse(R"(<rect class="a" width="1" height="1"/>
        <defs><style>.a { fill: red }</style></defs>
        <rect id="b" width="1" height="1"/>
        <style><![CDATA[#b { fill: blue }]]></style>)");
    REQUIRE(data.size() == 2);

    CHECK(data[0].style.fill == "red");
    CHECK(data[1].style.fill == "blue");
}

TEST_CASE("every selector of a grouped rule gets its declarations") {

    const auto data = parse(R"(<style>
            /* a comment, with a comma { and a brace } */
            .a, .b,
            #c { /* fill: green; */ fill: red; stroke: blue }
        </style>
        <rect class="a" width="1" height="1"/>
        <rect class="x b" width="1" height="1"/>
        <rect id="c" width="1" height="1"/>)");
    REQUIRE(data.size() == 3);

    for (const auto& d : data) {
        CHECK(d.style.fill == "red");
        CHECK(d.style.stroke == "blue");
    }
}

TEST_CASE("inline style beats a style sheet, which beats a presentation attribute") {

    const auto data = parse(R"(<style>.g { fill: lime }</style>
        <rect width="1" height="1" fill="red" style="fill:blue"/>
        <rect class="g" width="1" height="1" fill="red"/>
        <rect class="g" width="1" height="1" fill="red" style="fill:blue"/>)");
    REQUIRE(data.size() == 3);

    CHECK(data[0].style.fill == "blue");
    CHECK(data[1].style.fill == "lime");
    CHECK(data[2].style.fill == "blue");
}

TEST_CASE("stroke-miterlimit is read from an attribute and from a style") {

    const auto data = parse(R"(<rect width="1" height="1" stroke-miterlimit="1"/>
        <rect width="1" height="1" style="stroke-miterlimit:10"/>
        <rect width="1" height="1"/>)");
    REQUIRE(data.size() == 3);

    CHECK(data[0].style.strokeMiterLimit == 1.f);
    CHECK(data[1].style.strokeMiterLimit == 10.f);
    CHECK(data[2].style.strokeMiterLimit == 4.f);
}

TEST_CASE("opacity is 1 unless set and multiplies down the tree") {

    const auto data = parse(R"(<rect width="1" height="1"/>
        <g opacity="0.5">
            <rect width="1" height="1"/>
            <rect width="1" height="1" style="opacity:50%"/>
        </g>)");
    REQUIRE(data.size() == 3);

    CHECK(data[0].style.opacity == 1.f);
    CHECK(data[1].style.opacity == 0.5f);
    CHECK(data[2].style.opacity == 0.25f);
}

TEST_CASE("points may be separated by a comma and spaces") {

    const auto data = parse("<polygon points=\"0, 0 100 , 0\n\t100,100\"/><polyline points=\"0,0 10-5\"/>");
    REQUIRE(data.size() == 2);

    CHECK(data[0].path.subPaths.at(0)->curves.size() == 2);
    CHECK(covers(data[0], 0, 0, 100, 100));
    CHECK(covers(data[1], 0, -5, 10, 0));
}

TEST_CASE("translate with one argument moves along x only") {

    const auto data = parse(R"x(<rect width="1" height="1" transform="translate(10)"/>)x");
    REQUIRE(data.size() == 1);

    CHECK(covers(data[0], 10, 0, 11, 1));
}

TEST_CASE("the transforms of a list may have commas between them and spaces before the (") {

    for (const std::string list : {"translate(100,0) scale(2)", "translate(100,0),scale(2)", "translate (100 , 0) , scale\t(2)"}) {
        const auto data = parse("<rect width='10' height='10' transform='" + list + "'/>");
        REQUIRE(data.size() == 1);
        CHECK(covers(data[0], 100, 0, 120, 20));
    }
}

TEST_CASE("an arc is drawn where its transform puts it") {

    struct Case {
        std::string transform;
        float a, b, c, d;// as in matrix(a b c d 0 0)
    };
    const float cos30 = std::cos(math::PI / 6), sin30 = 0.5f, tan20 = std::tan(math::PI / 9);
    const std::vector<Case> cases{
            {"rotate(30)", cos30, sin30, -sin30, cos30},
            {"scale(-1 1)", -1, 0, 0, 1},
            {"scale(2 -3)", 2, 0, 0, -3},
            {"skewX(20)", 1, 0, tan20, 1},
            {"scale(2 3) rotate(30)", 2 * cos30, 3 * sin30, -2 * sin30, 3 * cos30}};

    for (const std::string arc : {"30 20 0 0 0", "30 20 0 1 0", "30 20 35 0 0", "30 20 35 0 1", "30 20 35 1 0", "30 20 35 1 1", "25 25 35 1 0"}) {

        const std::string path = "d='M10 20A" + arc + " 40 35'/>";
        const auto plain = parse("<path " + path).at(0).path.subPaths.at(0)->getSpacedPoints(400);

        for (const auto& [transform, a, b, c, d] : cases) {

            // The plain arc's points, each put through the matrix by hand.
            std::vector<Vector2> expected;
            for (const auto& p : plain) expected.emplace_back(a * p.x + c * p.y, b * p.x + d * p.y);

            const auto drawn = parse("<path transform='" + transform + "' " + path).at(0).path.subPaths.at(0)->getSpacedPoints(16);

            float worst = std::max(drawn.front().distanceTo(expected.front()), drawn.back().distanceTo(expected.back()));
            for (const auto& p : drawn) {
                float nearest = 1e9f;
                for (const auto& q : expected) nearest = std::min(nearest, p.distanceTo(q));
                worst = std::max(worst, nearest);
            }
            INFO(arc << " under " << transform);
            CHECK(worst < 0.5f);
        }
    }
}

TEST_CASE("a path at coordinates where a float's step is more than 1 makes its shape") {

    const auto data = parse(R"(<path d="M20000000 0h100v100h-100z"/>)");
    REQUIRE(data.size() == 1);
    CHECK(SVGLoader::createShapes(data[0]).size() == 1);
}

TEST_CASE("closepath returns to the start of its own subpath") {

    const auto data = parse(R"(<path d="M0 0 L10 0 M100 100 L110 100 L110 110 z l 5 5"/>)");
    REQUIRE(data.size() == 1);
    REQUIRE(data[0].path.subPaths.size() == 2);

    Box2 box;
    for (const auto& p : data[0].path.subPaths[1]->getPoints()) box.expandByPoint(p);
    CHECK(box.getMin().x == 100.f);
    CHECK(box.getMin().y == 100.f);
}

TEST_CASE("use draws the referenced element with its own position and style") {

    const auto data = parse(R"x(<defs><rect id="a" width="10" height="10"/></defs>
        <use href="#a" x="50" y="20" fill="red"/>
        <use xlink:href="#a" x="50" transform="scale(2)"/>
        <use href="#a" y="5"/>
        <use href="#missing"/>)x");
    REQUIRE(data.size() == 3);

    CHECK(covers(data[0], 50, 20, 60, 30));
    CHECK(data[0].style.fill == "red");
    CHECK(covers(data[1], 100, 0, 120, 20));
    CHECK(covers(data[2], 0, 5, 10, 15));
}

TEST_CASE("use of a symbol draws the symbol's content") {

    const auto data = parse(R"(<symbol id="s" fill="red"><rect width="1" height="1"/><circle r="2"/></symbol>
        <use href="#s" x="10"/>)");
    REQUIRE(data.size() == 2);

    CHECK(data[0].style.fill == "red");
    CHECK(covers(data[0], 10, 0, 11, 1));
}

TEST_CASE("a use that reaches itself draws nothing more") {

    CHECK(parse(R"(<g id="a"><rect width="1" height="1"/><use href="#a"/></g>)").size() == 1);
    CHECK(parse(R"(<use id="u" href="#u"/>)").empty());

    // Two groups that use each other: each draws its own rect and the other's.
    const auto data = parse(R"(<g id="a"><rect width="1" height="1"/><use href="#b"/></g>
        <g id="b"><rect width="1" height="1"/><use href="#a"/></g>)");
    CHECK(data.size() <= 6);
}
