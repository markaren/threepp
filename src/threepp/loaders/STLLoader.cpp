
#include "threepp/loaders/STLLoader.hpp"

#include "threepp/loaders/NumberText.hpp"
#include "threepp/utils/Log.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string_view>
#include <vector>

namespace {
    constinit threepp::log::Category kLog{"loader.stl"};
}

using namespace threepp;

namespace {

    constexpr bool isSpace(char c) {
        return c == ' ' || (c >= '\t' && c <= '\r');
    }

    // The bytes as text, from the first letter on: no byte order mark, no space before it.
    std::string_view textOf(const std::vector<char>& data) {

        std::string_view text(data.data(), data.size());
        if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
        while (!text.empty() && isSpace(text.front())) text.remove_prefix(1);
        return text;
    }

    // A binary STL has a fixed layout: 80-byte header + uint32 face count + 50 bytes/face
    // (12-byte normal + 3*12-byte vertices + 2-byte attribute). An ASCII STL is text
    // starting with "solid " followed by "facet"/"vertex" keywords. Some binary writers
    // also start the header with "solid", so the size check is the primary discriminator
    // (matching three.js' STLLoader heuristic), and a file of another size that holds a
    // zero byte is no text either.
    bool isBinary(const std::vector<char>& data) {

        constexpr size_t headerLength = 80;
        constexpr size_t faceLength = 12 * 4 + 2;// 50

        if (data.size() < headerLength + sizeof(uint32_t)) {
            // Too small to hold a binary header — must be (truncated) ASCII.
            return false;
        }

        uint32_t faces;
        std::memcpy(&faces, data.data() + headerLength, sizeof(uint32_t));

        const size_t expect = headerLength + sizeof(uint32_t) + static_cast<size_t>(faces) * faceLength;
        if (expect == data.size()) {
            return true;
        }

        const auto text = textOf(data);
        return !text.starts_with("solid") || text.find('\0') != std::string_view::npos;
    }

    std::shared_ptr<BufferGeometry> parseBinary(const std::vector<char>& data) {

        uint32_t faces;
        std::memcpy(&faces, data.data() + 80, sizeof(uint32_t));

        constexpr size_t dataOffset = 84;
        constexpr size_t faceLength = 12 * 4 + 2;

        const size_t expect = dataOffset + static_cast<size_t>(faces) * faceLength;
        if (data.size() < expect) {
            THREEPP_LOG(kLog, Error) << "The binary STL header claims " << faces
                                     << " faces, but the data is too short for them; nothing is loaded";
            return nullptr;
        }

        std::vector<float> vertices(static_cast<size_t>(faces) * 3 * 3);
        std::vector<float> normals(static_cast<size_t>(faces) * 3 * 3);

        for (uint32_t face = 0; face < faces; ++face) {
            const size_t start = dataOffset + static_cast<size_t>(face) * faceLength;

            float normalX, normalY, normalZ;
            std::memcpy(&normalX, data.data() + start + 0, 4);
            std::memcpy(&normalY, data.data() + start + 4, 4);
            std::memcpy(&normalZ, data.data() + start + 8, 4);

            for (int i = 1; i <= 3; ++i) {
                const size_t vertexStart = start + static_cast<size_t>(i) * 12;
                const size_t componentIdx = static_cast<size_t>(face) * 3 * 3 + static_cast<size_t>(i - 1) * 3;

                std::memcpy(&vertices[componentIdx + 0], data.data() + vertexStart + 0, 4);
                std::memcpy(&vertices[componentIdx + 1], data.data() + vertexStart + 4, 4);
                std::memcpy(&vertices[componentIdx + 2], data.data() + vertexStart + 8, 4);

                normals[componentIdx + 0] = normalX;
                normals[componentIdx + 1] = normalY;
                normals[componentIdx + 2] = normalZ;
            }
        }

        auto geometry = std::make_shared<BufferGeometry>();
        geometry->setAttribute("position", FloatBufferAttribute::create(vertices, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));

        return geometry;
    }

    std::shared_ptr<BufferGeometry> parseASCII(const std::vector<char>& data) {

        std::vector<float> vertices;
        std::vector<float> normals;

        auto rest = textOf(data);
        const auto nextToken = [&rest] {
            while (!rest.empty() && isSpace(rest.front())) rest.remove_prefix(1);
            size_t end = 0;
            while (end < rest.size() && !isSpace(rest[end])) ++end;
            const auto token = rest.substr(0, end);
            rest.remove_prefix(end);
            return token;
        };
        const auto nextVector = [&nextToken] {
            std::array<float, 3> v{};
            for (auto& component : v) detail::parseNumber(nextToken(), component);
            return v;
        };

        std::array<float, 3> normal{};

        for (auto token = nextToken(); !token.empty(); token = nextToken()) {
            if (token == "facet") {
                nextToken();// "normal"
                normal = nextVector();
                // Writers give a triangle without an area a normal of nan.
                if (!std::isfinite(normal[0]) || !std::isfinite(normal[1]) || !std::isfinite(normal[2])) normal = {};
            } else if (token == "vertex") {
                const auto vertex = nextVector();
                vertices.insert(vertices.end(), vertex.begin(), vertex.end());
                normals.insert(normals.end(), normal.begin(), normal.end());
            }
        }

        auto geometry = std::make_shared<BufferGeometry>();
        geometry->setAttribute("position", FloatBufferAttribute::create(vertices, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(normals, 3));

        return geometry;
    }

}// namespace


std::shared_ptr<BufferGeometry> STLLoader::load(const std::filesystem::path& path) const {

    if (!exists(path)) {
        THREEPP_LOG(kLog, Error) << "Cannot load " << absolute(path).string() << ": the file does not exist";
        return nullptr;
    }

    std::ifstream reader(path, std::ios::binary | std::ios::ate);
    if (!reader) {
        THREEPP_LOG(kLog, Error) << "Cannot open " << absolute(path).string();
        return nullptr;
    }

    const auto fileSize = static_cast<std::streamoff>(reader.tellg());
    if (fileSize <= 0) {
        THREEPP_LOG(kLog, Error) << "Cannot load " << absolute(path).string() << ": the file is empty";
        return nullptr;
    }
    reader.seekg(0, std::ios::beg);

    std::vector<char> data(static_cast<size_t>(fileSize));
    reader.read(data.data(), fileSize);

    return isBinary(data) ? parseBinary(data) : parseASCII(data);
}
