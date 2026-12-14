
#include "threepp/geometries/EdgesGeometry.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Triangle.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>

using namespace threepp;

namespace {

    Vector3 _v0;
    Vector3 _v1;
    Vector3 _normal;
    Triangle _triangle;

    struct EdgeData {
        unsigned int index0;
        unsigned int index1;
        Vector3 normal;
    };

    // A vertex's position in whole steps of 1 / precision: equal for two
    // vertices at one place, also where one has 0 and the other -0.
    using VertexKey = std::array<std::int64_t, 3>;

    struct VertexKeyHash {
        std::size_t operator()(const VertexKey& k) const {
            std::uint64_t h = 0;
            for (const auto v : k) h = (h ^ static_cast<std::uint64_t>(v)) * 0x9E3779B97F4A7C15ull, h ^= h >> 32u;
            return static_cast<std::size_t>(h);
        }
    };

}// namespace


EdgesGeometry::EdgesGeometry(const BufferGeometry& geometry, float thresholdAngle) {

    const auto precisionPoints = 4;
    const auto precision = std::pow(10.0, precisionPoints);
    const auto thresholdDot = std::cos(math::DEG2RAD * thresholdAngle);

    const auto indexAttr = geometry.getIndex();
    const auto positionAttr = geometry.getAttribute<float>("position");
    const auto indexCount = indexAttr ? indexAttr->count() : positionAttr->count();

    std::vector<unsigned int> indexArr{0, 0, 0};
    std::vector vertKeys{'a', 'b', 'c'};
    std::array<std::uint32_t, 3> hashes{};

    // Each place a vertex lies at, numbered as it is first met; an edge is
    // keyed by its two numbers.
    std::unordered_map<VertexKey, std::uint32_t, VertexKeyHash> places;
    const auto placeOf = [&](const Vector3& v) {
        const VertexKey key{std::llround(v.x * precision), std::llround(v.y * precision), std::llround(v.z * precision)};
        return places.emplace(key, static_cast<std::uint32_t>(places.size())).first->second;
    };

    std::unordered_map<std::uint64_t, std::optional<EdgeData>> edgeData;
    std::vector<float> vertices;
    for (int i = 0; i + 2 < indexCount; i += 3) {

        if (indexAttr) {

            indexArr[0] = indexAttr->getX(i);
            indexArr[1] = indexAttr->getX(i + 1);
            indexArr[2] = indexAttr->getX(i + 2);

        } else {

            indexArr[0] = i;
            indexArr[1] = i + 1;
            indexArr[2] = i + 2;
        }

        Vector3 a, b, c;
        positionAttr->setFromBufferAttribute(a, indexArr[0]);
        positionAttr->setFromBufferAttribute(b, indexArr[1]);
        positionAttr->setFromBufferAttribute(c, indexArr[2]);
        _triangle.set(a, b, c);
        _triangle.getNormal(_normal);

        // create hashes for the edge from the vertices
        hashes = {placeOf(a), placeOf(b), placeOf(c)};

        // skip degenerate triangles
        if (hashes[0] == hashes[1] || hashes[1] == hashes[2] || hashes[2] == hashes[0]) {

            continue;
        }

        // iterate over every edge
        for (unsigned j = 0; j < 3; j++) {

            // get the first and next vertex making up the edge
            const auto jNext = (j + 1) % 3;
            const std::uint64_t vecHash0 = hashes[j];
            const std::uint64_t vecHash1 = hashes[jNext];
            const auto v0 = _triangle[vertKeys[j]];
            const auto v1 = _triangle[vertKeys[jNext]];

            const auto hash = (vecHash0 << 32u) | vecHash1;
            const auto reverseHash = (vecHash1 << 32u) | vecHash0;

            if (edgeData.contains(reverseHash) && edgeData.at(reverseHash)) {

                // if we found a sibling edge add it into the vertex array if
                // it meets the angle threshold and delete the edge from the map.
                if (_normal.dot(edgeData[reverseHash]->normal) <= thresholdDot) {

                    vertices.insert(vertices.end(), {v0.x, v0.y, v0.z});
                    vertices.insert(vertices.end(), {v1.x, v1.y, v1.z});
                }

                edgeData[reverseHash] = std::nullopt;

            } else if (!(edgeData[hash])) {

                // if we've already got an edge here then skip adding a new one
                edgeData[hash] = {

                        indexArr[j],
                        indexArr[jNext],
                        _normal,

                };
            }
        }
    }

    // iterate over all remaining, unmatched edges and add them to the vertex array
    for (const auto& [key, data] : edgeData) {

        if (data) {

            positionAttr->setFromBufferAttribute(_v0, data->index0);
            positionAttr->setFromBufferAttribute(_v1, data->index1);

            vertices.insert(vertices.end(), {_v0.x, _v0.y, _v0.z});
            vertices.insert(vertices.end(), {_v1.x, _v1.y, _v1.z});
        }
    }

    this->setAttribute("position", FloatBufferAttribute::create(vertices, 3));
}

const std::string& EdgesGeometry::type() const {

    static const std::string typeName = "EdgesGeometry";
    return typeName;
}

std::shared_ptr<EdgesGeometry> EdgesGeometry::create(const BufferGeometry& geometry, float thresholdAngle) {

    return std::shared_ptr<EdgesGeometry>(new EdgesGeometry(geometry, thresholdAngle));
}
