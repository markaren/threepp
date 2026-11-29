#include "WeightLoader.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace rfdetr {

namespace {

    // What a tensor's header may say: well past anything the exporters write, and low enough that a damaged file
    // is stopped before it sizes anything.
    constexpr uint32_t kMaxNameLen = 1024;
    constexpr uint32_t kMaxRank = 8;

    template<typename T>
    T readLE(std::ifstream& f) {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        if (!f) throw std::runtime_error("rfdetr::parseWeightBinary: unexpected end of file");
        return v;
    }

    // The number of values a tensor of this shape holds; a scalar (no dimensions) holds one. From 2^31 on it
    // returns 2^31, more than the 32-bit data size of a tensor can hold, so such a shape never matches a size.
    uint64_t elementCount(const std::vector<uint32_t>& shape) {
        constexpr uint64_t kTooMany = uint64_t(1) << 31;
        for (const uint32_t s : shape)
            if (s == 0) return 0;
        uint64_t n = 1;
        for (const uint32_t s : shape) {
            n *= s;
            if (n >= kTooMany) return kTooMany;
        }
        return n;
    }

    std::string shapeString(const std::vector<uint32_t>& shape) {
        std::string s = "[";
        for (size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
        return s + "]";
    }

}// namespace

Weights parseWeightBinary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("rfdetr::parseWeightBinary: cannot open '" + path + "'");

    // What is left of the file: no count in a header may ask for more than is there.
    f.seekg(0, std::ios::end);
    const auto fileSize = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    const auto remaining = [&]() -> uint64_t {
        const std::streamoff at = f.tellg();
        return at < 0 ? 0 : fileSize - static_cast<uint64_t>(at);
    };

    char magic[4]{};
    f.read(magic, 4);
    if (!f || std::strncmp(magic, "YOLO", 4) != 0)
        throw std::runtime_error("rfdetr::parseWeightBinary: bad magic in '" + path + "'");

    uint32_t version = readLE<uint32_t>(f);
    if (version != 1)
        throw std::runtime_error("rfdetr::parseWeightBinary: unsupported version "
                                 + std::to_string(version));

    uint32_t numTensors = readLE<uint32_t>(f);
    // each tensor takes at least the three 4-byte fields around its name, shape and data
    if (numTensors > remaining() / 12)
        throw std::runtime_error("rfdetr::parseWeightBinary: '" + path + "' lists " + std::to_string(numTensors)
                                 + " tensors, more than it has room for");

    Weights w;
    w.data.reserve(numTensors);
    w.shapes.reserve(numTensors);

    for (uint32_t t = 0; t < numTensors; ++t) {
        uint32_t nameLen = readLE<uint32_t>(f);
        if (nameLen > kMaxNameLen || nameLen > remaining())
            throw std::runtime_error("rfdetr::parseWeightBinary: tensor " + std::to_string(t)
                                     + " has a name of " + std::to_string(nameLen) + " bytes");
        std::string name(nameLen, '\0');
        f.read(name.data(), nameLen);
        if (!f) throw std::runtime_error("rfdetr::parseWeightBinary: failed reading tensor name");

        uint32_t ndim = readLE<uint32_t>(f);
        if (ndim > kMaxRank || uint64_t(ndim) * sizeof(uint32_t) > remaining())
            throw std::runtime_error("rfdetr::parseWeightBinary: '" + name + "' has "
                                     + std::to_string(ndim) + " dimensions");
        std::vector<uint32_t> shape(ndim);
        for (auto& s : shape) s = readLE<uint32_t>(f);

        uint32_t dataBytes = readLE<uint32_t>(f);
        if (dataBytes % sizeof(float) != 0)
            throw std::runtime_error("rfdetr::parseWeightBinary: non-float4 data size for '"
                                     + name + "'");
        if (dataBytes > remaining())
            throw std::runtime_error("rfdetr::parseWeightBinary: '" + name + "' has " + std::to_string(dataBytes)
                                     + " bytes of data but the file has " + std::to_string(remaining()) + " left");
        if (dataBytes / sizeof(float) != elementCount(shape))
            throw std::runtime_error("rfdetr::parseWeightBinary: '" + name + "' has "
                                     + std::to_string(dataBytes / sizeof(float)) + " values for the shape "
                                     + shapeString(shape));

        std::vector<float> data(dataBytes / sizeof(float));
        f.read(reinterpret_cast<char*>(data.data()), dataBytes);
        if (!f) throw std::runtime_error("rfdetr::parseWeightBinary: failed reading data for '"
                                         + name + "'");

        w.data[name]   = std::move(data);
        w.shapes[name] = std::move(shape);
    }

    return w;
}

}// namespace rfdetr
