
#include "threepp/loaders/SVGLoader.hpp"

#include "threepp/extras/ShapeUtils.hpp"
#include "threepp/loaders/svg/SVGFunctions.hpp"
#include "threepp/utils/StringUtils.hpp"

#include "pugixml.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iterator>
#include <sstream>
#include <unordered_map>
#include <unordered_set>


using namespace threepp;

namespace {

    std::vector<std::string> units{"mm", "cm", "in", "pt", "pc", "px"};

    std::unordered_map<std::string, std::unordered_map<std::string, float>> unitConversion{
            {"mm", {{"mm", 1.f}, {"cm", 0.1f}, {"in", 1.f / 25.4f}, {"pt", 72.f / 25.4f}, {"pc", 6.f / 25.4f}, {"px", -1.f}}},
            {"cm", {{"mm", 10.f}, {"cm", 1.f}, {"in", 1.f / 2.54f}, {"pt", 72.f / 2.54f}, {"pc", 6.f / 2.54f}, {"px", -1.f}}},
            {"in", {{"mm", 25.4f}, {"cm", 2.54f}, {"in", 1.f}, {"pt", 72.f}, {"pc", 6.f}, {"px", -1.f}}},
            {"pt", {{"mm", 25.4f / 72.f}, {"cm", 2.54f / 72.f}, {"in", 1.f / 72.f}, {"pt", 1.f}, {"pc", 6.f / 72.f}, {"px", -1.f}}},
            {"pc", {{"mm", 25.4f / 6.f}, {"cm", 2.54f / 6.f}, {"in", 1.f / 6.f}, {"pt", 72.f / 6.f}, {"pc", 1.f}, {"px", -1.f}}},
            {"px", {{"px", 1.f}}}};

    // CSS declarations by property name.
    using Declarations = std::unordered_map<std::string, std::string>;

    // The presentation attributes that Style holds.
    constexpr const char* kStyleProperties[] = {
            "display", "fill", "fill-opacity", "fill-rule", "opacity", "stroke", "stroke-linecap",
            "stroke-linejoin", "stroke-miterlimit", "stroke-opacity", "stroke-width", "visibility"};

    // <use> elements expanded per document, which bounds uses that multiply each other.
    constexpr unsigned int kMaxUses = 1'000'000;

    // Reads "key: value; key: value", a later declaration replacing an earlier one.
    void parseDeclarations(const std::string& text, Declarations& declarations) {

        for (const auto& declaration : utils::split(text, ';')) {

            const auto colon = declaration.find(':');
            if (colon == std::string::npos) continue;

            const auto key = utils::trim(declaration.substr(0, colon));
            const auto value = utils::trim(declaration.substr(colon + 1));
            if (!key.empty() && !value.empty()) declarations[key] = value;
        }
    }

    // A number and the text after it, or nullopt if the text does not start with one.
    std::optional<std::pair<float, std::string>> parseNumber(const std::string& text) {

        char* end = nullptr;
        const auto value = std::strtof(text.c_str(), &end);
        if (end == text.c_str()) return std::nullopt;

        return std::pair{value, utils::trim(std::string(end))};
    }

    // 0..1, written as a number or a percentage.
    std::optional<float> parseOpacity(const std::string& text) {

        const auto number = parseNumber(text);
        if (!number || (!number->second.empty() && number->second != "%")) return std::nullopt;

        const auto value = number->second == "%" ? number->first / 100 : number->first;
        return std::clamp(value, 0.f, 1.f);
    }

    // The coordinates of one path command. A command takes them in sets of a fixed
    // size, and an incomplete set at the end is dropped.
    std::vector<float> pathNumbers(char type, const std::string& data) {

        size_t stride;
        switch (std::tolower(static_cast<unsigned char>(type))) {
            case 'h':
            case 'v': stride = 1; break;
            case 'm':
            case 'l':
            case 't': stride = 2; break;
            case 's':
            case 'q': stride = 4; break;
            case 'c': stride = 6; break;
            case 'a': stride = 7; break;
            default: return {};
        }

        // An arc's two flags may be written without separators.
        auto numbers = stride == 7 ? svg::parseFloats(data, {3, 4}, 7) : svg::parseFloats(data);
        numbers.resize(numbers.size() - numbers.size() % stride);

        return numbers;
    }

}// namespace

ShapePath parsePathNode(const pugi::xml_node& node);

unsigned int pointsToStrokeWithBuffers(
        std::vector<Vector2> points,
        const SVGLoader::Style& style,
        unsigned int arcDivisions,
        float minDistance,
        std::vector<float>& vertices,
        std::vector<float>& normals,
        std::vector<float>& uvs,
        unsigned int vertexOffset = 0);

std::shared_ptr<BufferGeometry> pointsToStroke(
        const std::vector<Vector2>& points,
        const SVGLoader::Style& style,
        unsigned int arcDivisions,
        float minDistance);

struct SVGLoader::Impl {

    SVGLoader* scope;

    std::vector<SVGData> paths;
    std::unordered_map<std::string, Declarations> styleSheets;// by selector
    std::unordered_map<std::string, pugi::xml_node> ids;

    std::vector<Matrix3> transformStack;
    Matrix3 currentTransform;

    std::unordered_set<std::string> usesInProgress;
    unsigned int useCount = 0;

    explicit Impl(SVGLoader& scope): scope(&scope) {}

    std::vector<SVGData> load(const pugi::xml_node& node);

    void indexDocument(const pugi::xml_node& node);

    [[nodiscard]] float parseFloatWithUnits(float value, const std::string& theUnit = "px") const;

    [[nodiscard]] float parseFloatWithUnits(const std::string& str) const;

    [[nodiscard]] std::optional<float> parseLength(const std::string& str) const;

    void parseNode(const pugi::xml_node& node, const Style& style);

    void parseElement(const pugi::xml_node& node, Style style);

    void parseUse(const pugi::xml_node& node, const Style& style);

    void pushNodeTransform(const pugi::xml_node& node);

    [[nodiscard]] Matrix3 parseNodeTransform(const pugi::xml_node& node) const;

    /*
        * According to https://www.w3.org/TR/SVG/shapes.html#RectElementRXAttribute
        * rounded corner should be rendered to elliptical arc, but bezier curve does the job well enough
        */
    [[nodiscard]] ShapePath parseRectNode(const pugi::xml_node& node) const;

    // <polygon> is closed, <polyline> is not.
    [[nodiscard]] ShapePath parsePointsNode(const pugi::xml_node& node, bool close) const;

    [[nodiscard]] ShapePath parseCircleNode(const pugi::xml_node& node) const;

    [[nodiscard]] ShapePath parseEllipseNode(const pugi::xml_node& node) const;

    [[nodiscard]] ShapePath parseLineNode(const pugi::xml_node& node) const;

    void parseStyleSheet(const pugi::xml_node& node);

    void applyStyleSheetRules(const std::string& selector, Declarations& declarations) const;

    // What the attributes and the style sheets say of an element itself.
    [[nodiscard]] Declarations declarationsOf(const pugi::xml_node& node) const;

    [[nodiscard]] Style parseStyle(const pugi::xml_node& node, Style style) const;
};

std::vector<SVGLoader::SVGData> SVGLoader::load(const std::filesystem::path& filePath) {

    pugi::xml_document doc;
    pugi::xml_parse_result result = doc.load_file(filePath.c_str());
    if (!result) {
        throw std::runtime_error("Unable to load XML:  " + filePath.string());
    }

    return pimpl_->load(doc);
}

std::vector<SVGLoader::SVGData> SVGLoader::parse(const std::string& text) {

    pugi::xml_document doc;
    pugi::xml_parse_result result = doc.load_string(text.c_str());
    if (!result) {
        throw std::runtime_error("Unable to parse XML content");
    }

    return pimpl_->load(doc);
}

std::vector<Shape> SVGLoader::createShapes(const SVGData& data) {

    const auto& shapePath = data.path;

    constexpr auto BIGNUMBER = 999999999.f;

    auto scanlineMinX = BIGNUMBER;
    auto scanlineMaxX = -BIGNUMBER;

    std::vector<svg::SimplePath> simplePaths;
    const auto& subPaths = shapePath.subPaths;
    std::ranges::transform(subPaths, std::back_inserter(simplePaths), [&](const auto& p) {
        const auto& points = p->getPoints();
        float maxY = -BIGNUMBER;
        float minY = BIGNUMBER;
        float maxX = -BIGNUMBER;
        float minX = BIGNUMBER;

        //points.forEach(p => p.y *= -1);

        for (unsigned i = 0; i < points.size(); i++) {

            const auto& p = points[i];

            if (p.y > maxY) {

                maxY = p.y;
            }

            if (p.y < minY) {

                minY = p.y;
            }

            if (p.x > maxX) {

                maxX = p.x;
            }

            if (p.x < minX) {

                minX = p.x;
            }
        }

        //
        // Past both ends, also where 1 is less than the step between two floats.
        const auto margin = 1 + 1e-6f * std::max(std::abs(minX), std::abs(maxX));

        if (scanlineMaxX <= maxX) {

            scanlineMaxX = maxX + margin;
        }

        if (scanlineMinX >= minX) {

            scanlineMinX = minX - margin;
        }

        return svg::SimplePath{p->curves, points, shapeutils::isClockWise(points), -1, Box2({minX, minY}, {maxX, maxY})};
    });

    // simplePaths = simplePaths.filter( sp => sp.points.length > 1 );
    for (auto it = simplePaths.begin(); it != simplePaths.end();) {
        if (it->points.size() > 1) {
            ++it;
        } else {
            it = simplePaths.erase(it);
        }
    }

    for (unsigned identifier = 0; identifier < simplePaths.size(); identifier++) {

        simplePaths[identifier].identifier = identifier;
    }

    std::vector<std::optional<svg::AHole>> isAHole;
    std::ranges::transform(simplePaths, std::back_inserter(isAHole), [&](const auto& p) {
        return isHoleTo(p, simplePaths, scanlineMinX, scanlineMaxX, data.style.fillRule);
    });

    std::vector<Shape> shapesToReturn;
    for (const auto& p : simplePaths) {

        const auto amIAHole = isAHole[p.identifier];

        if (amIAHole && !amIAHole->isHole) {

            Shape& shape = shapesToReturn.emplace_back();
            shape.curves = p.curves;

            for (const auto& h : isAHole) {

                if (h && h->isHole && h->_for == p.identifier) {

                    const auto& hole = simplePaths[h->identifier];
                    auto path = std::make_shared<Path>();
                    path->curves = hole.curves;
                    shape.holes.emplace_back(path);
                }
            }
        }
    }

    return shapesToReturn;
}

SVGLoader::SVGLoader()
    : pimpl_(std::make_unique<Impl>(*this)) {}

std::shared_ptr<BufferGeometry> SVGLoader::pointsToStroke(const std::vector<Vector2>& points, const SVGLoader::Style& style, unsigned int arcDivisions, float minDistance) {
    return ::pointsToStroke(points, style, arcDivisions, minDistance);
}

SVGLoader::~SVGLoader() = default;


unsigned int pointsToStrokeWithBuffers(
        std::vector<Vector2> points,
        const SVGLoader::Style& style,
        unsigned int arcDivisions,
        float minDistance,
        std::vector<float>& vertices,
        std::vector<float>& normals,
        std::vector<float>& uvs,
        unsigned int vertexOffset) {

    // This function can be called to update existing arrays or buffers.
    // Accepts same parameters as pointsToStroke, plus the buffers and optional offset.
    // Param vertexOffset: Offset vertices to start writing in the buffers (3 elements/vertex for vertices and normals, and 2 elements/vertex for uvs)
    // Returns number of written vertices / normals / uvs pairs
    // if 'vertices' parameter is undefined no triangles will be generated, but the returned vertices count will still be valid (useful to preallocate the buffers)
    // 'normals' and 'uvs' buffers are optional

    Vector2 tempV2_1;
    Vector2 tempV2_2;
    Vector2 tempV2_3;
    Vector2 tempV2_4;
    Vector2 tempV2_5;
    Vector2 tempV2_6;
    Vector2 tempV2_7;
    Vector2 lastPointL;
    Vector2 lastPointR;
    Vector2 point0L;
    Vector2 point0R;
    Vector2 currentPointL;
    Vector2 currentPointR;
    Vector2 nextPointL;
    Vector2 nextPointR;
    Vector2 innerPoint;
    Vector2 outerPoint;

    svg::removeDuplicatedPoints(points, minDistance);

    auto numPoints = points.size();

    if (numPoints < 2) return 0;

    bool isClosed = points[0].equals(points[numPoints - 1]);

    Vector2 currentPoint;
    Vector2 previousPoint = points[0];
    std::optional<Vector2> nextPoint;

    float strokeWidth2 = style.strokeWidth / 2;

    float deltaU = 1.f / static_cast<float>(numPoints - 1);
    float u0 = 0, u1;

    bool innerSideModified{};
    bool joinIsOnLeftSide{};
    bool isMiter{};
    bool initialJoinIsOnLeftSide = false;

    size_t numVertices = 0;
    auto currentCoordinate = vertexOffset * 3;
    auto currentCoordinateUV = vertexOffset * 2;

    // Get initial left and right stroke points
    svg::getNormal(points[0], points[1], tempV2_1).multiplyScalar(strokeWidth2);
    lastPointL.copy(points[0]).sub(tempV2_1);
    lastPointR.copy(points[0]).add(tempV2_1);
    point0L.copy(lastPointL);
    point0R.copy(lastPointR);

    auto addVertex = [&](const Vector2& position, float u, float v) {
        vertices.resize(currentCoordinate + 3);
        vertices[currentCoordinate] = position.x;
        vertices[currentCoordinate + 1] = position.y;
        vertices[currentCoordinate + 2] = 0;

        normals.resize(currentCoordinate + 3);
        normals[currentCoordinate] = 0;
        normals[currentCoordinate + 1] = 0;
        normals[currentCoordinate + 2] = 1;

        currentCoordinate += 3;

        uvs.resize(currentCoordinateUV + 2);
        uvs[currentCoordinateUV] = u;
        uvs[currentCoordinateUV + 1] = v;

        currentCoordinateUV += 2;

        numVertices += 3;
    };

    auto makeSegmentTriangles = [&]() {
        addVertex(lastPointR, u0, 1);
        addVertex(lastPointL, u0, 0);
        addVertex(currentPointL, u1, 0);

        addVertex(lastPointR, u0, 1);
        addVertex(currentPointL, u1, 1);
        addVertex(currentPointR, u1, 0);
    };

    auto makeSegmentWithBevelJoin = [&](bool joinIsOnLeftSide, bool innerSideModified, float u) {
        if (innerSideModified) {

            // Optimized segment + bevel triangles

            if (joinIsOnLeftSide) {

                // Path segments triangles

                addVertex(lastPointR, u0, 1);
                addVertex(lastPointL, u0, 0);
                addVertex(currentPointL, u1, 0);

                addVertex(lastPointR, u0, 1);
                addVertex(currentPointL, u1, 0);
                addVertex(innerPoint, u1, 1);

                // Bevel join triangle

                addVertex(currentPointL, u, 0);
                addVertex(nextPointL, u, 0);
                addVertex(innerPoint, u, 0.5f);

            } else {

                // Path segments triangles

                addVertex(lastPointR, u0, 1);
                addVertex(lastPointL, u0, 0);
                addVertex(currentPointR, u1, 1);

                addVertex(lastPointL, u0, 0);
                addVertex(innerPoint, u1, 0);
                addVertex(currentPointR, u1, 1);

                // Bevel join triangle

                addVertex(currentPointR, u, 1);
                addVertex(nextPointR, u, 0);
                addVertex(innerPoint, u, 0.5f);
            }

        } else {

            // Bevel join triangle. The segment triangles are done in the main loop

            if (joinIsOnLeftSide) {

                addVertex(currentPointL, u, 0);
                addVertex(nextPointL, u, 0);
                addVertex(currentPoint, u, 0.5f);

            } else {

                addVertex(currentPointR, u, 1);
                addVertex(nextPointR, u, 0);
                addVertex(currentPoint, u, 0.5f);
            }
        }
    };

    auto createSegmentTrianglesWithMiddleSection = [&](bool joinIsOnLeftSide, bool innerSideModified) {
        if (innerSideModified) {

            if (joinIsOnLeftSide) {

                addVertex(lastPointR, u0, 1);
                addVertex(lastPointL, u0, 0);
                addVertex(currentPointL, u1, 0);

                addVertex(lastPointR, u0, 1);
                addVertex(currentPointL, u1, 0);
                addVertex(innerPoint, u1, 1);

                addVertex(currentPointL, u0, 0);
                addVertex(currentPoint, u1, 0.5f);
                addVertex(innerPoint, u1, 1);

                addVertex(currentPoint, u1, 0.5f);
                addVertex(nextPointL, u0, 0);
                addVertex(innerPoint, u1, 1);

            } else {

                addVertex(lastPointR, u0, 1);
                addVertex(lastPointL, u0, 0);
                addVertex(currentPointR, u1, 1);

                addVertex(lastPointL, u0, 0);
                addVertex(innerPoint, u1, 0);
                addVertex(currentPointR, u1, 1);

                addVertex(currentPointR, u0, 1);
                addVertex(innerPoint, u1, 0);
                addVertex(currentPoint, u1, 0.5f);

                addVertex(currentPoint, u1, 0.5f);
                addVertex(innerPoint, u1, 0);
                addVertex(nextPointR, u0, 1);
            }
        }
    };


    auto makeCircularSector = [&](const Vector2& center, const Vector2& p1, const Vector2& p2, float u, float v) {
        // param p1, p2: Points in the circle arc.
        // p1 and p2 are in clockwise direction.

        tempV2_1.copy(p1).sub(center).normalize();
        tempV2_2.copy(p2).sub(center).normalize();

        float angle = math::PI;
        const auto dot = tempV2_1.dot(tempV2_2);
        if (std::abs(dot) < 1) angle = std::abs(std::acos(dot));

        angle /= static_cast<float>(arcDivisions);

        tempV2_3.copy(p1);

        for (unsigned i = 0, il = arcDivisions - 1; i < il; i++) {

            tempV2_4.copy(tempV2_3).rotateAround(center, angle);

            addVertex(tempV2_3, u, v);
            addVertex(tempV2_4, u, v);
            addVertex(center, u, 0.5f);

            tempV2_3.copy(tempV2_4);
        }

        addVertex(tempV2_4, u, v);
        addVertex(p2, u, v);
        addVertex(center, u, 0.5f);
    };


    auto addCapGeometry = [&](const Vector2& center, const Vector2& p1, const Vector2& p2, bool joinIsOnLeftSide, bool start, float u) {
        // param center: End point of the path
        // param p1, p2: Left and right cap points

        if (style.strokeLineCap == "round") {

            if (start) {

                makeCircularSector(center, p2, p1, u, 0.5f);

            } else {

                makeCircularSector(center, p1, p2, u, 0.5f);
            }

        } else if (style.strokeLineCap == "square") {
            if (start) {

                tempV2_1.subVectors(p1, center);
                tempV2_2.set(tempV2_1.y, -tempV2_1.x);

                tempV2_3.addVectors(tempV2_1, tempV2_2).add(center);
                tempV2_4.subVectors(tempV2_2, tempV2_1).add(center);

                // Modify already existing vertices
                if (joinIsOnLeftSide) {

                    tempV2_3.toArray(vertices, 1 * 3);
                    tempV2_4.toArray(vertices, 0 * 3);
                    tempV2_4.toArray(vertices, 3 * 3);

                } else {

                    tempV2_3.toArray(vertices, 1 * 3);
                    tempV2_3.toArray(vertices, 3 * 3);
                    tempV2_4.toArray(vertices, 0 * 3);
                }

            } else {

                tempV2_1.subVectors(p2, center);
                tempV2_2.set(tempV2_1.y, -tempV2_1.x);

                tempV2_3.addVectors(tempV2_1, tempV2_2).add(center);
                tempV2_4.subVectors(tempV2_2, tempV2_1).add(center);

                const auto vl = vertices.size();

                // Modify already existing vertices
                if (joinIsOnLeftSide) {

                    tempV2_3.toArray(vertices, vl - 1 * 3);
                    tempV2_4.toArray(vertices, vl - 2 * 3);
                    tempV2_4.toArray(vertices, vl - 4 * 3);

                } else {

                    tempV2_3.toArray(vertices, vl - 2 * 3);
                    tempV2_4.toArray(vertices, vl - 1 * 3);
                    tempV2_4.toArray(vertices, vl - 4 * 3);
                }
            }
        }
    };

    for (unsigned iPoint = 1; iPoint < numPoints; iPoint++) {

        currentPoint = points[iPoint];

        // Get next point
        if (iPoint == numPoints - 1) {

            if (isClosed) {

                // Skip duplicated initial point
                nextPoint = points[1];

            } else
                nextPoint = std::nullopt;

        } else {

            nextPoint = points[iPoint + 1];
        }

        // Normal of previous segment in tempV2_1
        auto& normal1 = tempV2_1;
        svg::getNormal(previousPoint, currentPoint, normal1);

        tempV2_3.copy(normal1).multiplyScalar(strokeWidth2);
        currentPointL.copy(currentPoint).sub(tempV2_3);
        currentPointR.copy(currentPoint).add(tempV2_3);

        u1 = u0 + deltaU;

        innerSideModified = false;

        if (nextPoint) {

            // Normal of next segment in tempV2_2
            svg::getNormal(currentPoint, *nextPoint, tempV2_2);

            tempV2_3.copy(tempV2_2).multiplyScalar(strokeWidth2);
            nextPointL.copy(currentPoint).sub(tempV2_3);
            nextPointR.copy(currentPoint).add(tempV2_3);

            joinIsOnLeftSide = true;
            tempV2_3.subVectors(*nextPoint, previousPoint);
            if (normal1.dot(tempV2_3) < 0) {

                joinIsOnLeftSide = false;
            }

            if (iPoint == 1) initialJoinIsOnLeftSide = joinIsOnLeftSide;

            tempV2_3.subVectors(*nextPoint, currentPoint);
            tempV2_3.normalize();
            const auto dot = std::abs(normal1.dot(tempV2_3));

            // If path is straight, don't create join
            if (dot > std::numeric_limits<float>::epsilon()) {

                // Compute inner and outer segment intersections
                const auto miterSide = strokeWidth2 / dot;
                tempV2_3.multiplyScalar(-miterSide);
                tempV2_4.subVectors(currentPoint, previousPoint);
                tempV2_5.copy(tempV2_4).setLength(miterSide).add(tempV2_3);
                innerPoint.copy(tempV2_5).negate();
                const auto miterLength2 = tempV2_5.length();
                const auto segmentLengthPrev = tempV2_4.length();
                tempV2_4.divideScalar(segmentLengthPrev);
                tempV2_6.subVectors(*nextPoint, currentPoint);
                const auto segmentLengthNext = tempV2_6.length();
                tempV2_6.divideScalar(segmentLengthNext);
                // Check that previous and next segments doesn't overlap with the innerPoint of intersection
                if (tempV2_4.dot(innerPoint) < segmentLengthPrev && tempV2_6.dot(innerPoint) < segmentLengthNext) {

                    innerSideModified = true;
                }

                outerPoint.copy(tempV2_5).add(currentPoint);
                innerPoint.add(currentPoint);

                isMiter = false;

                if (innerSideModified) {

                    if (joinIsOnLeftSide) {

                        nextPointR.copy(innerPoint);
                        currentPointR.copy(innerPoint);

                    } else {

                        nextPointL.copy(innerPoint);
                        currentPointL.copy(innerPoint);
                    }

                } else {

                    // The segment triangles are generated here if there was overlapping

                    makeSegmentTriangles();
                }

                if (style.strokeLineJoin == "bevel") {

                    makeSegmentWithBevelJoin(joinIsOnLeftSide, innerSideModified, u1);

                } else if (style.strokeLineJoin == "round") {

                    // Segment triangles

                    createSegmentTrianglesWithMiddleSection(joinIsOnLeftSide, innerSideModified);

                    // Join triangles

                    if (joinIsOnLeftSide) {

                        makeCircularSector(currentPoint, currentPointL, nextPointL, u1, 0);

                    } else {

                        makeCircularSector(currentPoint, nextPointR, currentPointR, u1, 1);
                    }
                } else {

                    const auto miterFraction = (strokeWidth2 * style.strokeMiterLimit) / miterLength2;

                    if (miterFraction < 1) {

                        // The join miter length exceeds the miter limit

                        if (style.strokeLineJoin != "miter-clip") {

                            // NOTE: in three.js this lives in a `switch (strokeLineJoin)` and the
                            // following `break` exits that switch. Here the switch was flattened to
                            // if/else, so a `break` would wrongly terminate the per-point for-loop and
                            // cut the stroke short at the first over-limit miter (e.g. sharp mane spikes).
                            makeSegmentWithBevelJoin(joinIsOnLeftSide, innerSideModified, u1);

                        } else {

                            // Segment triangles

                            createSegmentTrianglesWithMiddleSection(joinIsOnLeftSide, innerSideModified);

                            // Miter-clip join triangles

                            if (joinIsOnLeftSide) {

                                tempV2_6.subVectors(outerPoint, currentPointL).multiplyScalar(miterFraction).add(currentPointL);
                                tempV2_7.subVectors(outerPoint, nextPointL).multiplyScalar(miterFraction).add(nextPointL);

                                addVertex(currentPointL, u1, 0);
                                addVertex(tempV2_6, u1, 0);
                                addVertex(currentPoint, u1, 0.5f);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(tempV2_6, u1, 0);
                                addVertex(tempV2_7, u1, 0);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(tempV2_7, u1, 0);
                                addVertex(nextPointL, u1, 0);

                            } else {

                                tempV2_6.subVectors(outerPoint, currentPointR).multiplyScalar(miterFraction).add(currentPointR);
                                tempV2_7.subVectors(outerPoint, nextPointR).multiplyScalar(miterFraction).add(nextPointR);

                                addVertex(currentPointR, u1, 1);
                                addVertex(tempV2_6, u1, 1);
                                addVertex(currentPoint, u1, 0.5f);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(tempV2_6, u1, 1);
                                addVertex(tempV2_7, u1, 1);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(tempV2_7, u1, 1);
                                addVertex(nextPointR, u1, 1);
                            }
                        }

                    } else {

                        // Miter join segment triangles

                        if (innerSideModified) {

                            // Optimized segment + join triangles

                            if (joinIsOnLeftSide) {

                                addVertex(lastPointR, u0, 1);
                                addVertex(lastPointL, u0, 0);
                                addVertex(outerPoint, u1, 0);

                                addVertex(lastPointR, u0, 1);
                                addVertex(outerPoint, u1, 0);
                                addVertex(innerPoint, u1, 1);

                            } else {

                                addVertex(lastPointR, u0, 1);
                                addVertex(lastPointL, u0, 0);
                                addVertex(outerPoint, u1, 1);

                                addVertex(lastPointL, u0, 0);
                                addVertex(innerPoint, u1, 0);
                                addVertex(outerPoint, u1, 1);
                            }


                            if (joinIsOnLeftSide) {

                                nextPointL.copy(outerPoint);

                            } else {

                                nextPointR.copy(outerPoint);
                            }


                        } else {

                            // Add extra miter join triangles

                            if (joinIsOnLeftSide) {

                                addVertex(currentPointL, u1, 0);
                                addVertex(outerPoint, u1, 0);
                                addVertex(currentPoint, u1, 0.5f);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(outerPoint, u1, 0);
                                addVertex(nextPointL, u1, 0);

                            } else {

                                addVertex(currentPointR, u1, 1);
                                addVertex(outerPoint, u1, 1);
                                addVertex(currentPoint, u1, 0.5f);

                                addVertex(currentPoint, u1, 0.5f);
                                addVertex(outerPoint, u1, 1);
                                addVertex(nextPointR, u1, 1);
                            }
                        }

                        isMiter = true;
                    }
                }

            } else {

                // The segment triangles are generated here when two consecutive points are collinear

                makeSegmentTriangles();
            }

        } else {

            // The segment triangles are generated here if it is the ending segment

            makeSegmentTriangles();
        }

        if (!isClosed && iPoint == numPoints - 1) {

            // Start line endcap
            addCapGeometry(points[0], point0L, point0R, joinIsOnLeftSide, true, u0);
        }

        // Increment loop variables

        u0 = u1;

        previousPoint = currentPoint;

        lastPointL.copy(nextPointL);
        lastPointR.copy(nextPointR);
    }

    if (!isClosed) {

        // Ending line endcap
        addCapGeometry(currentPoint, currentPointL, currentPointR, joinIsOnLeftSide, false, u1);

    } else if (innerSideModified) {

        // Modify path first segment vertices to adjust to the segments inner and outer intersections

        auto& lastOuter = outerPoint;
        auto& lastInner = innerPoint;

        if (initialJoinIsOnLeftSide != joinIsOnLeftSide) {

            lastOuter = innerPoint;
            lastInner = outerPoint;
        }

        if (joinIsOnLeftSide) {

            if (isMiter || initialJoinIsOnLeftSide) {

                lastInner.toArray(vertices, 0 * 3);
                lastInner.toArray(vertices, 3 * 3);

                if (isMiter) {

                    lastOuter.toArray(vertices, 1 * 3);
                }
            }

        } else {

            if (isMiter || !initialJoinIsOnLeftSide) {

                lastInner.toArray(vertices, 1 * 3);
                lastInner.toArray(vertices, 3 * 3);

                if (isMiter) {

                    lastOuter.toArray(vertices, 0 * 3);
                }
            }
        }
    }

    return numVertices;
}

std::vector<SVGLoader::SVGData> SVGLoader::Impl::load(const pugi::xml_node& node) {

    paths.clear();
    styleSheets.clear();
    ids.clear();
    transformStack.clear();
    currentTransform.identity();
    usesInProgress.clear();
    useCount = 0;

    const auto root = node.child("svg");

    // Style sheets and ids first: both may be referred to before they appear.
    indexDocument(root);

    parseNode(root, {"#000", 1, 1, 1, "miter", "butt", 4});

    return paths;
}

void SVGLoader::Impl::indexDocument(const pugi::xml_node& node) {

    if (node.type() != pugi::xml_node_type::node_element) return;

    if (std::string_view(node.name()) == "style") parseStyleSheet(node);
    if (const auto id = node.attribute("id")) ids.emplace(id.value(), node);

    for (const auto& child : node.children()) {

        indexDocument(child);
    }
}

void SVGLoader::Impl::parseStyleSheet(const pugi::xml_node& node) {

    std::string css = node.child_value();

    // Comments first: they may hold braces and commas.
    for (auto start = css.find("/*"); start != std::string::npos; start = css.find("/*", start)) {

        const auto end = css.find("*/", start + 2);
        css.replace(start, end == std::string::npos ? std::string::npos : end + 2 - start, " ");
    }

    // Innermost blocks only, so that the rules inside an @media block are read.
    size_t previous = 0;
    for (auto close = css.find('}'); close != std::string::npos; close = css.find('}', previous)) {

        const auto open = css.rfind('{', close);
        if (open != std::string::npos && open >= previous) {

            const auto before = open == 0 ? std::string::npos : css.find_last_of("{};", open - 1);
            const auto start = before == std::string::npos ? 0 : before + 1;
            const auto body = css.substr(open + 1, close - open - 1);

            for (const auto& selector : utils::split(css.substr(start, open - start), ',')) {

                parseDeclarations(body, styleSheets[utils::trim(selector)]);
            }
        }

        previous = close + 1;
    }
}

void SVGLoader::Impl::applyStyleSheetRules(const std::string& selector, Declarations& declarations) const {

    const auto it = styleSheets.find(selector);
    if (it == styleSheets.end()) return;

    for (const auto& [key, value] : it->second) {

        declarations[key] = value;
    }
}

void SVGLoader::Impl::parseNode(const pugi::xml_node& node, const Style& style) {

    if (node.type() != pugi::xml_node_type::node_element) return;

    const auto depth = transformStack.size();

    // A malformed value costs its element and what is inside it, not the file.
    try {

        parseElement(node, style);

    } catch (const std::exception& e) {

        THREEPP_LOG(svg::kLogSvg, Warn) << "<" << node.name() << "> is skipped: " << e.what();
    }

    transformStack.resize(depth);

    if (depth > 0) {

        currentTransform.copy(transformStack.back());

    } else {

        currentTransform.identity();
    }
}

void SVGLoader::Impl::parseElement(const pugi::xml_node& node, Style style) {

    // Not drawn, and nothing in it either, whatever that says.
    const auto own = declarationsOf(node);
    if (const auto display = own.find("display"); display != own.end() && display->second == "none") return;

    pushNodeTransform(node);

    bool traverseChildNodes = true;

    std::optional<ShapePath> path;

    std::string nodeName{node.name()};
    if (nodeName == "svg") {

        style = parseStyle(node, style);

    } else if (nodeName == "g") {

        style = parseStyle(node, style);

    } else if (nodeName == "path") {

        style = parseStyle(node, style);
        if (node.attribute("d")) {
            path = parsePathNode(node);
        }

    } else if (nodeName == "rect") {

        style = parseStyle(node, style);
        path = parseRectNode(node);

    } else if (nodeName == "polygon") {

        style = parseStyle(node, style);
        path = parsePointsNode(node, true);

    } else if (nodeName == "polyline") {

        style = parseStyle(node, style);
        path = parsePointsNode(node, false);

    } else if (nodeName == "circle") {

        style = parseStyle(node, style);
        path = parseCircleNode(node);

    } else if (nodeName == "ellipse") {

        style = parseStyle(node, style);
        path = parseEllipseNode(node);

    } else if (nodeName == "line") {

        style = parseStyle(node, style);
        path = parseLineNode(node);

    } else if (nodeName == "use") {

        parseUse(node, parseStyle(node, style));
        traverseChildNodes = false;

    } else if (nodeName == "style" || nodeName == "defs" || nodeName == "clipPath" || nodeName == "mask" ||
               nodeName == "symbol" || nodeName == "marker" || nodeName == "pattern") {

        // Never painted where they stand: indexDocument() has read the style
        // sheets, and <use> draws what it refers to.
        traverseChildNodes = false;
    }

    if (path) {

        // Neither the text's colour nor a gradient is one a path can have.
        if (style.fill && !style.fill->empty() && *style.fill != "none" && *style.fill != "currentColor" && !style.fill->starts_with("url(")) {

            // setStyle linearizes from sRGB by default (ColorManagement), matching
            // three.js's path.color.setStyle(fill, SRGBColorSpace).
            path->color.setStyle(*style.fill);
        }

        svg::transformPath(*path, currentTransform);

        const auto& m = currentTransform.elements;
        paths.emplace_back(SVGData{style, *path, std::sqrt(std::abs(m[0] * m[4] - m[1] * m[3]))});
    }

    if (traverseChildNodes) {

        for (const auto& n : node.children()) {

            parseNode(n, style);
        }
    }
}

void SVGLoader::Impl::parseUse(const pugi::xml_node& node, const Style& style) {

    auto href = node.attribute("href");
    if (!href) href = node.attribute("xlink:href");

    const std::string reference = href.value();
    const auto id = reference.starts_with('#') ? reference.substr(1) : std::string{};

    const auto it = ids.find(id);
    if (it == ids.end()) {

        THREEPP_LOG(svg::kLogSvg, Warn) << "<use> of '" << reference << "', which is not an element of this file, draws nothing";
        return;
    }

    const auto target = it->second;

    // A use of itself or of an ancestor, directly or through other uses, would not end.
    for (auto n = node; n; n = n.parent()) {

        if (n == target) return;
    }
    if (usesInProgress.contains(id)) return;

    if (useCount >= kMaxUses) {

        THREEPP_LOG_ONCE(svg::kLogSvg, Warn) << "More than " << kMaxUses << " <use> elements; the rest draw nothing";
        return;
    }
    ++useCount;
    usesInProgress.insert(id);

    if (std::string_view(target.name()) == "symbol") {

        const auto symbolStyle = parseStyle(target, style);
        for (const auto& child : target.children()) {

            parseNode(child, symbolStyle);
        }

    } else {

        parseNode(target, style);
    }

    usesInProgress.erase(id);
}

float SVGLoader::Impl::parseFloatWithUnits(float value, const std::string& theUnit) const {

    float scale;

    if (theUnit == "px" && scope->defaultUnit != "px") {

        // Conversion scale from  pixels to inches, then to default units

        scale = unitConversion.at("in").at(scope->defaultUnit) / scope->defaultDPI;

    } else {

        scale = unitConversion.at(theUnit).at(scope->defaultUnit);

        if (scale < 0) {

            // Conversion scale to pixels

            scale = unitConversion.at(theUnit).at("in") * scope->defaultDPI;
        }
    }

    return scale * value;
}

float SVGLoader::Impl::parseFloatWithUnits(const std::string& str) const {

    return parseLength(str).value_or(0.f);
}

std::optional<float> SVGLoader::Impl::parseLength(const std::string& str) const {

    const auto number = parseNumber(str);
    if (!number) return std::nullopt;

    const auto& [value, unit] = *number;
    if (unit.empty()) return parseFloatWithUnits(value);
    if (std::ranges::find(units, unit) == units.end()) return std::nullopt;

    return parseFloatWithUnits(value, unit);
}

void SVGLoader::Impl::pushNodeTransform(const pugi::xml_node& node) {

    if (!(node.attribute("transform") || (std::string(node.name()) == "use" && (node.attribute("x") || node.attribute("y"))))) {

        return;
    }

    auto transform = parseNodeTransform(node);

    if (!transformStack.empty()) {

        transform.premultiply(transformStack[transformStack.size() - 1]);
    }

    currentTransform.copy(transform);
    transformStack.emplace_back(transform);
}

Matrix3 SVGLoader::Impl::parseNodeTransform(const pugi::xml_node& node) const {

    Matrix3 transform;
    Matrix3 currentTransform;
    // Matrix3 tempTransform0;
    Matrix3 tempTransform1;
    Matrix3 tempTransform2;
    Matrix3 tempTransform3;

    if (std::string(node.name()) == "use" && (node.attribute("x") || node.attribute("y"))) {

        const auto tx = parseFloatWithUnits(node.attribute("x").as_string("0"));
        const auto ty = parseFloatWithUnits(node.attribute("y").as_string("0"));

        transform.translate(tx, ty);
    }

    if (node.attribute("transform")) {

        const auto transformsTexts = utils::split(node.attribute("transform").value(), ')');

        for (int tIndex = static_cast<int>(transformsTexts.size()) - 1; tIndex >= 0; tIndex--) {

            // commas may stand between the transforms, and spaces before the '('
            auto transformText = utils::trim(transformsTexts[tIndex]);
            transformText.erase(0, transformText.find_first_not_of(", \t\r\n"));

            if (transformText.empty()) continue;

            const auto openParPos = transformText.find('(');
            const auto closeParPos = transformText.size();

            if (openParPos != std::string::npos && openParPos > 0 && openParPos < closeParPos) {

                const auto transformType = utils::trim(transformText.substr(0, openParPos));

                const auto array = svg::parseFloats(transformText.substr(openParPos + 1, closeParPos - openParPos - 1));

                currentTransform.identity();

                if (transformType == "translate") {

                    if (!array.empty()) {

                        const auto tx = array[0];
                        auto ty = 0.f;

                        if (array.size() >= 2) {

                            ty = array[1];
                        }

                        currentTransform.translate(tx, ty);
                    }
                } else if (transformType == "rotate") {

                    if (!array.empty()) {

                        float angle = 0;
                        float cx = 0;
                        float cy = 0;

                        // Angle
                        angle = -array[0] * math::PI / 180;

                        if (array.size() >= 3) {

                            // Center x, y
                            cx = array[1];
                            cy = array[2];
                        }

                        // Rotate around center (cx, cy)
                        tempTransform1.identity().translate(-cx, -cy);
                        tempTransform2.identity().rotate(angle);
                        tempTransform3.multiplyMatrices(tempTransform2, tempTransform1);
                        tempTransform1.identity().translate(cx, cy);
                        currentTransform.multiplyMatrices(tempTransform1, tempTransform3);
                    }

                } else if (transformType == "scale") {

                    if (!array.empty()) {

                        const auto scaleX = array[0];
                        auto scaleY = scaleX;

                        if (array.size() >= 2) {

                            scaleY = array[1];
                        }

                        currentTransform.scale(scaleX, scaleY);
                    }
                } else if (transformType == "skewX") {

                    if (array.size() == 1) {

                        currentTransform.set(
                                1, std::tan(array[0] * math::PI / 180), 0,
                                0, 1, 0,
                                0, 0, 1);
                    }

                } else if (transformType == "skewY") {

                    if (array.size() == 1) {

                        currentTransform.set(
                                1, 0, 0,
                                std::tan(array[0] * math::PI / 180), 1, 0,
                                0, 0, 1);
                    }

                } else if (transformType == "matrix") {

                    if (array.size() == 6) {

                        currentTransform.set(
                                array[0], array[2], array[4],
                                array[1], array[3], array[5],
                                0, 0, 1);
                    }
                }
            }

            transform.premultiply(currentTransform);
        }
    }

    return transform;
}

ShapePath SVGLoader::Impl::parseRectNode(const pugi::xml_node& node) const {

    const auto x = parseFloatWithUnits(node.attribute("x").as_string("0"));
    const auto y = parseFloatWithUnits(node.attribute("y").as_string("0"));
    const auto w = parseFloatWithUnits(node.attribute("width").as_string("0"));
    const auto h = parseFloatWithUnits(node.attribute("height").as_string("0"));

    // A radius that is not given takes the other one's value, and neither reaches
    // past half the side it rounds (the SVG spec's clamp).
    const auto rxAttr = node.attribute("rx");
    const auto ryAttr = node.attribute("ry");
    const auto rx = std::min(parseFloatWithUnits((rxAttr ? rxAttr : ryAttr).as_string("0")), w / 2);
    const auto ry = std::min(parseFloatWithUnits((ryAttr ? ryAttr : rxAttr).as_string("0")), h / 2);

    // Ellipse arc to Bezier approximation Coefficient (Inversed). See:
    // https://spencermortensen.com/articles/bezier-circle/
    constexpr float bci = 1 - 0.551915024494f;

    ShapePath path;

    // top left
    path.moveTo(x + rx, y);

    // top right
    path.lineTo(x + w - rx, y);
    if (rx != 0 || ry != 0) {

        path.bezierCurveTo(x + w - rx * bci, y, x + w, y + ry * bci, x + w, y + ry);
    }

    // bottom right
    path.lineTo(x + w, y + h - ry);
    if (rx != 0 || ry != 0) {

        path.bezierCurveTo(x + w, y + h - ry * bci, x + w - rx * bci, y + h, x + w - rx, y + h);
    }

    // bottom left
    path.lineTo(x + rx, y + h);
    if (rx != 0 || ry != 0) {

        path.bezierCurveTo(x + rx * bci, y + h, x, y + h - ry * bci, x, y + h - ry);
    }

    // back to top left
    path.lineTo(x, y + ry);
    if (rx != 0 || ry != 0) {

        path.bezierCurveTo(x, y + ry * bci, x + rx * bci, y, x + rx, y);
    }

    return path;
}

ShapePath SVGLoader::Impl::parsePointsNode(const pugi::xml_node& node, bool close) const {

    // Separated as in path data. A last number without a partner is dropped.
    const auto numbers = svg::parseFloats(node.attribute("points").value());

    ShapePath path;

    for (size_t i = 0; i + 1 < numbers.size(); i += 2) {

        const auto x = parseFloatWithUnits(numbers[i]);
        const auto y = parseFloatWithUnits(numbers[i + 1]);

        if (i == 0) {

            path.moveTo(x, y);

        } else {

            path.lineTo(x, y);
        }
    }

    if (path.currentPath) path.currentPath->autoClose = close;

    return path;
}

ShapePath SVGLoader::Impl::parseCircleNode(const pugi::xml_node& node) const {

    const auto x = parseFloatWithUnits(node.attribute("cx").as_string("0"));
    const auto y = parseFloatWithUnits(node.attribute("cy").as_string("0"));
    const auto r = parseFloatWithUnits(node.attribute("r").as_string("0"));

    auto subpath = std::make_shared<Path>();
    subpath->absarc(x, y, r, 0, math::PI * 2);
    subpath->autoClose = true;// its ends are a rounding error apart

    ShapePath path;
    path.subPaths.emplace_back(subpath);

    return path;
}

ShapePath SVGLoader::Impl::parseEllipseNode(const pugi::xml_node& node) const {

    const auto x = parseFloatWithUnits(node.attribute("cx").as_string("0"));
    const auto y = parseFloatWithUnits(node.attribute("cy").as_string("0"));
    const auto rx = parseFloatWithUnits(node.attribute("rx").as_string("0"));
    const auto ry = parseFloatWithUnits(node.attribute("ry").as_string("0"));

    auto subpath = std::make_shared<Path>();
    subpath->absellipse(x, y, rx, ry, 0, math::PI * 2);
    subpath->autoClose = true;

    ShapePath path;
    path.subPaths.emplace_back(subpath);

    return path;
}

ShapePath SVGLoader::Impl::parseLineNode(const pugi::xml_node& node) const {

    const auto x1 = parseFloatWithUnits(node.attribute("x1").as_string("0"));
    const auto y1 = parseFloatWithUnits(node.attribute("y1").as_string("0"));
    const auto x2 = parseFloatWithUnits(node.attribute("x2").as_string("0"));
    const auto y2 = parseFloatWithUnits(node.attribute("y2").as_string("0"));

    ShapePath path;
    path.moveTo(x1, y1);
    path.lineTo(x2, y2);
    path.currentPath->autoClose = false;

    return path;
}

Declarations SVGLoader::Impl::declarationsOf(const pugi::xml_node& node) const {

    // The cascade, weakest first: presentation attributes, style sheet rules (by
    // specificity), the style attribute. Only the winning value is read.
    Declarations declarations;

    for (const auto* property : kStyleProperties) {

        if (const auto attribute = node.attribute(property)) declarations[property] = utils::trim(attribute.value());
    }

    const std::string tag = node.name();

    std::vector<std::string> classes;
    std::istringstream classList{node.attribute("class").value()};
    for (std::string cls; classList >> cls;) classes.emplace_back("." + cls);

    for (const auto& cls : classes) applyStyleSheetRules(cls, declarations);
    for (const auto& cls : classes) applyStyleSheetRules(tag + cls, declarations);

    if (const auto attribute = node.attribute("id")) {

        const auto selector = "#" + utils::trim(attribute.value());
        applyStyleSheetRules(selector, declarations);
        applyStyleSheetRules(tag + selector, declarations);
    }

    parseDeclarations(node.attribute("style").value(), declarations);

    return declarations;
}

SVGLoader::Style SVGLoader::Impl::parseStyle(const pugi::xml_node& node, Style style) const {

    const auto declarations = declarationsOf(node);

    if (const auto attribute = node.attribute("id")) style.id = attribute.value();

    // "inherit", and a value that cannot be read, leave the parent's value.
    const auto find = [&](const char* property) -> const std::string* {
        const auto it = declarations.find(property);
        if (it == declarations.end() || it->second.empty() || it->second == "inherit") return nullptr;
        return &it->second;
    };

    if (const auto v = find("fill")) style.fill = *v;
    if (const auto v = find("fill-rule")) style.fillRule = *v;
    if (const auto v = find("stroke")) style.stroke = *v;
    if (const auto v = find("stroke-linejoin")) style.strokeLineJoin = *v;
    if (const auto v = find("stroke-linecap")) style.strokeLineCap = *v;
    if (const auto v = find("visibility")) style.visibility = !(*v == "hidden" || *v == "collapse");

    if (const auto v = find("fill-opacity")) style.fillOpacity = parseOpacity(*v).value_or(style.fillOpacity);
    if (const auto v = find("stroke-opacity")) style.strokeOpacity = parseOpacity(*v).value_or(style.strokeOpacity);

    // opacity is the element's own, so it compounds with the ancestors'.
    if (const auto v = find("opacity")) style.opacity *= parseOpacity(*v).value_or(1.f);

    if (const auto v = find("stroke-width")) {

        if (const auto width = parseLength(*v)) style.strokeWidth = std::max(0.f, *width);
    }

    if (const auto v = find("stroke-miterlimit")) {

        if (const auto limit = parseNumber(*v)) style.strokeMiterLimit = std::max(0.f, limit->first);
    }

    return style;
}

ShapePath parsePathNode(const pugi::xml_node& node) {

    ShapePath path;

    Vector2 point;
    Vector2 control;

    Vector2 firstPoint;// of the current subpath, where closepath returns to

    const std::string d = node.attribute("d").value();

    // A command is a letter and what follows up to the next one. 'e' is not a
    // command letter: it belongs to a number's exponent.
    const auto nextCommand = [&d](size_t from) {
        for (; from < d.size(); ++from) {
            const char c = d[from];
            if (((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) && c != 'e' && c != 'E') break;
        }
        return from;
    };

    for (size_t start = nextCommand(0), end = 0; start < d.size(); start = end) {

        end = nextCommand(start + 1);

        const std::string command = d.substr(start, end - start);

        const auto type = command[0];
        const auto data = utils::trim(command.substr(1));

        // Without a moveto there is no point to draw from.
        if (path.subPaths.empty() && type != 'M' && type != 'm') {

            THREEPP_LOG(svg::kLogSvg, Warn) << "Path data that does not start with a moveto draws nothing";
            break;
        }

        std::vector<float> numbers;

        switch (type) {

            case 'M':
                numbers = pathNumbers(type, data);
                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    point.x = numbers[j + 0];
                    point.y = numbers[j + 1];
                    control.x = point.x;
                    control.y = point.y;

                    if (j == 0) {

                        path.moveTo(point.x, point.y);
                        firstPoint.copy(point);

                    } else {

                        path.lineTo(point.x, point.y);
                    }                }

                break;

            case 'H':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j++) {

                    point.x = numbers[j];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'V':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j++) {

                    point.y = numbers[j];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'L':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    point.x = numbers[j + 0];
                    point.y = numbers[j + 1];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'C':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 6) {

                    path.bezierCurveTo(
                            numbers[j + 0],
                            numbers[j + 1],
                            numbers[j + 2],
                            numbers[j + 3],
                            numbers[j + 4],
                            numbers[j + 5]);
                    control.x = numbers[j + 2];
                    control.y = numbers[j + 3];
                    point.x = numbers[j + 4];
                    point.y = numbers[j + 5];                }

                break;

            case 'S':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 4) {

                    path.bezierCurveTo(
                            svg::getReflection(point.x, control.x),
                            svg::getReflection(point.y, control.y),
                            numbers[j + 0],
                            numbers[j + 1],
                            numbers[j + 2],
                            numbers[j + 3]);
                    control.x = numbers[j + 0];
                    control.y = numbers[j + 1];
                    point.x = numbers[j + 2];
                    point.y = numbers[j + 3];                }

                break;

            case 'Q':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 4) {

                    path.quadraticCurveTo(
                            numbers[j + 0],
                            numbers[j + 1],
                            numbers[j + 2],
                            numbers[j + 3]);
                    control.x = numbers[j + 0];
                    control.y = numbers[j + 1];
                    point.x = numbers[j + 2];
                    point.y = numbers[j + 3];                }

                break;

            case 'T':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    const auto rx = svg::getReflection(point.x, control.x);
                    const auto ry = svg::getReflection(point.y, control.y);
                    path.quadraticCurveTo(
                            rx,
                            ry,
                            numbers[j + 0],
                            numbers[j + 1]);
                    control.x = rx;
                    control.y = ry;
                    point.x = numbers[j + 0];
                    point.y = numbers[j + 1];                }

                break;

            case 'A':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 7) {

                    // skip command if start point == end point
                    if (numbers[j + 5] == point.x && numbers[j + 6] == point.y) continue;

                    const auto start = point.clone();
                    point.x = numbers[j + 5];
                    point.y = numbers[j + 6];
                    control.x = point.x;
                    control.y = point.y;
                    svg::parseArcCommand(
                            path, numbers[j], numbers[j + 1], numbers[j + 2], numbers[j + 3], numbers[j + 4], start, point);                }

                break;

            case 'm':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    point.x += numbers[j + 0];
                    point.y += numbers[j + 1];
                    control.x = point.x;
                    control.y = point.y;

                    if (j == 0) {

                        path.moveTo(point.x, point.y);
                        firstPoint.copy(point);

                    } else {

                        path.lineTo(point.x, point.y);
                    }                }

                break;

            case 'h':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j++) {

                    point.x += numbers[j];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'v':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j++) {

                    point.y += numbers[j];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'l':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    point.x += numbers[j + 0];
                    point.y += numbers[j + 1];
                    control.x = point.x;
                    control.y = point.y;
                    path.lineTo(point.x, point.y);                }

                break;

            case 'c':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 6) {

                    path.bezierCurveTo(
                            point.x + numbers[j + 0],
                            point.y + numbers[j + 1],
                            point.x + numbers[j + 2],
                            point.y + numbers[j + 3],
                            point.x + numbers[j + 4],
                            point.y + numbers[j + 5]);
                    control.x = point.x + numbers[j + 2];
                    control.y = point.y + numbers[j + 3];
                    point.x += numbers[j + 4];
                    point.y += numbers[j + 5];                }

                break;

            case 's':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 4) {

                    path.bezierCurveTo(
                            svg::getReflection(point.x, control.x),
                            svg::getReflection(point.y, control.y),
                            point.x + numbers[j + 0],
                            point.y + numbers[j + 1],
                            point.x + numbers[j + 2],
                            point.y + numbers[j + 3]);
                    control.x = point.x + numbers[j + 0];
                    control.y = point.y + numbers[j + 1];
                    point.x += numbers[j + 2];
                    point.y += numbers[j + 3];                }

                break;

            case 'q':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 4) {

                    path.quadraticCurveTo(
                            point.x + numbers[j + 0],
                            point.y + numbers[j + 1],
                            point.x + numbers[j + 2],
                            point.y + numbers[j + 3]);
                    control.x = point.x + numbers[j + 0];
                    control.y = point.y + numbers[j + 1];
                    point.x += numbers[j + 2];
                    point.y += numbers[j + 3];                }

                break;

            case 't':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 2) {

                    const auto rx = svg::getReflection(point.x, control.x);
                    const auto ry = svg::getReflection(point.y, control.y);
                    path.quadraticCurveTo(
                            rx,
                            ry,
                            point.x + numbers[j + 0],
                            point.y + numbers[j + 1]);
                    control.x = rx;
                    control.y = ry;
                    point.x = point.x + numbers[j + 0];
                    point.y = point.y + numbers[j + 1];                }

                break;

            case 'a':
                numbers = pathNumbers(type, data);

                for (unsigned j = 0, jl = numbers.size(); j < jl; j += 7) {

                    // skip command if no displacement
                    if (numbers[j + 5] == 0 && numbers[j + 6] == 0) continue;

                    const auto start = point.clone();
                    point.x += numbers[j + 5];
                    point.y += numbers[j + 6];
                    control.x = point.x;
                    control.y = point.y;
                    svg::parseArcCommand(
                            path, numbers[j], numbers[j + 1], numbers[j + 2], numbers[j + 3], numbers[j + 4], start, point);                }

                break;

            case 'Z':
            case 'z':
                path.currentPath->autoClose = true;

                if (!path.currentPath->curves.empty()) {

                    // Reset point to beginning of Path
                    point.copy(firstPoint);
                    path.currentPath->currentPoint.copy(point);
                }

                break;

            default:
                THREEPP_LOG(svg::kLogSvg, Warn) << "Path command '" << command << "' is not supported and is skipped";
        }
    }

    return path;
}

std::shared_ptr<BufferGeometry> pointsToStroke(const std::vector<Vector2>& points, const SVGLoader::Style& style, unsigned int arcDivisions, float minDistance) {

    std::vector<float> vertices;
    std::vector<float> normals;
    std::vector<float> uvs;

    if (pointsToStrokeWithBuffers(points, style, arcDivisions, minDistance, vertices, normals, uvs) == 0) {

        return nullptr;
    }

    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(vertices, 3));
    geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));
    geometry->setAttribute("uv", FloatBufferAttribute::create(uvs, 2));

    return geometry;
}
