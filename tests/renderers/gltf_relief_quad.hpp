// A glTF quad whose normal map tilts every normal up the picture, for the GL
// and Vulkan tests of which way a renderer reads a glTF normal map
// (GLGltfNormalMap_test, VulkanGltfNormalMap_test).
//
// The quad is 2 x 2 m in the XY plane, facing +Z, and its UVs put the picture
// upright on it the glTF way: v = 0 along the top edge. Up the picture is
// therefore world +Y, and the map's normal, (0, 0.6, 0.8) in tangent space,
// leans the surface towards +Y. Lit from above it shades bright, lit from
// below dark; a renderer that reads the map upside down does the opposite.
//
// TANGENT is optional: glTF's +X with w = +1, whose bitangent cross(N, T) * w
// is +Y. The clearcoat variant puts the same map on the clearcoat layer of a
// black, rough base instead (KHR_materials_clearcoat), so only the coat's
// highlight shows where its normal points.
//
// Declarations only from stb_image_write: threepp compiles the implementation
// and every test links threepp (as tests/loaders/tiny_png.hpp does).

#ifndef THREEPP_TESTS_RENDERERS_GLTF_RELIEF_QUAD_HPP
#define THREEPP_TESTS_RENDERERS_GLTF_RELIEF_QUAD_HPP

#include "external/stb/stb_image_write.h"

#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace reliefquad {

    // The normal the map holds, in its own frame: x right, y up the picture.
    constexpr float kTiltY = 0.6f;
    constexpr float kTiltZ = 0.8f;

    struct Options {
        bool tangents = false; // a TANGENT attribute on the primitive
        bool clearcoat = false;// the map on the clearcoat layer, not the base
    };

    namespace detail {

        inline void appendBytes(void* context, void* data, int size) {
            auto* out = static_cast<std::vector<uint8_t>*>(context);
            const auto* bytes = static_cast<const uint8_t*>(data);
            out->insert(out->end(), bytes, bytes + size);
        }

        // 4 x 4 RGB, every texel the tilted normal encoded as n * 0.5 + 0.5.
        inline std::vector<uint8_t> normalMapPng() {
            const auto encode = [](float n) { return static_cast<uint8_t>(n * 127.5f + 127.5f + 0.5f); };
            std::vector<uint8_t> rgb;
            for (int i = 0; i < 16; ++i) {
                rgb.push_back(encode(0.f));
                rgb.push_back(encode(kTiltY));
                rgb.push_back(encode(kTiltZ));
            }
            std::vector<uint8_t> png;
            stbi_write_png_to_func(&appendBytes, &png, 4, 4, 3, rgb.data(), 4 * 3);
            return png;
        }

        struct Bin {
            std::vector<uint8_t> data;

            size_t put(const void* src, size_t bytes) {
                while (data.size() % 4) data.push_back(0);
                const size_t offset = data.size();
                const auto* p = static_cast<const uint8_t*>(src);
                data.insert(data.end(), p, p + bytes);
                return offset;
            }
        };

        inline void append32(std::vector<uint8_t>& out, uint32_t v) {
            for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }

        inline std::string view(size_t offset, size_t length) {
            return R"({"buffer":0,"byteOffset":)" + std::to_string(offset) +
                   R"(,"byteLength":)" + std::to_string(length) + "}";
        }

    }// namespace detail

    // The .glb's bytes.
    inline std::vector<uint8_t> glb(const Options& options) {

        const float positions[] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
        const float normals[] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
        const float uvs[] = {0, 1, 1, 1, 1, 0, 0, 0};// v = 0 along the top edge
        const float tangents[] = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
        const uint16_t indices[] = {0, 1, 2, 0, 2, 3};
        const auto png = detail::normalMapPng();

        detail::Bin bin;
        const size_t posOff = bin.put(positions, sizeof(positions));
        const size_t nrmOff = bin.put(normals, sizeof(normals));
        const size_t uvOff = bin.put(uvs, sizeof(uvs));
        const size_t tanOff = bin.put(tangents, sizeof(tangents));
        const size_t idxOff = bin.put(indices, sizeof(indices));
        const size_t pngOff = bin.put(png.data(), png.size());

        const std::string base = options.clearcoat ? "[0,0,0,1]" : "[1,1,1,1]";
        std::string material = R"({"pbrMetallicRoughness":{"baseColorFactor":)" + base +
                               R"(,"metallicFactor":0,"roughnessFactor":1})";
        if (options.clearcoat) {
            material += R"(,"extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":1,)"
                        R"("clearcoatRoughnessFactor":0.2,"clearcoatNormalTexture":{"index":0}}}})";
        } else {
            material += R"(,"normalTexture":{"index":0}})";
        }

        std::string attributes = R"("POSITION":0,"NORMAL":1,"TEXCOORD_0":2)";
        if (options.tangents) attributes += R"(,"TANGENT":3)";

        std::string json = std::string(R"({"asset":{"version":"2.0"},)") +
                           (options.clearcoat ? R"("extensionsUsed":["KHR_materials_clearcoat"],)" : "") +
                           R"("buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],)" +
                           R"("bufferViews":[)" +
                           detail::view(posOff, sizeof(positions)) + "," +
                           detail::view(nrmOff, sizeof(normals)) + "," +
                           detail::view(uvOff, sizeof(uvs)) + "," +
                           detail::view(tanOff, sizeof(tangents)) + "," +
                           detail::view(idxOff, sizeof(indices)) + "," +
                           detail::view(pngOff, png.size()) + "]," +
                           R"("accessors":[)"
                           R"({"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},)"
                           R"({"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},)"
                           R"({"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},)"
                           R"({"bufferView":3,"componentType":5126,"count":4,"type":"VEC4"},)"
                           R"({"bufferView":4,"componentType":5123,"count":6,"type":"SCALAR"}],)"
                           R"("images":[{"bufferView":5,"mimeType":"image/png"}],)"
                           R"("textures":[{"source":0}],)"
                           R"("materials":[)" + material + "]," +
                           R"("meshes":[{"primitives":[{"attributes":{)" + attributes + R"(},"indices":4,"material":0}]}],)"
                           R"("nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0})";

        while (json.size() % 4) json.push_back(' ');
        auto& b = bin.data;
        while (b.size() % 4) b.push_back(0);

        std::vector<uint8_t> out;
        detail::append32(out, 0x46546C67);// "glTF"
        detail::append32(out, 2);
        detail::append32(out, static_cast<uint32_t>(12 + 8 + json.size() + 8 + b.size()));
        detail::append32(out, static_cast<uint32_t>(json.size()));
        detail::append32(out, 0x4E4F534A);// "JSON"
        out.insert(out.end(), json.begin(), json.end());
        detail::append32(out, static_cast<uint32_t>(b.size()));
        detail::append32(out, 0x004E4942);// "BIN\0"
        out.insert(out.end(), b.begin(), b.end());
        return out;
    }

    // The quad as GLTFLoader loads it, or null when it does not load.
    inline std::shared_ptr<threepp::Mesh> load(const Options& options) {
        threepp::GLTFLoader loader;
        auto result = loader.load(glb(options));
        if (!result || !result->scene) return nullptr;
        std::shared_ptr<threepp::Mesh> mesh;
        result->scene->traverse([&](threepp::Object3D& o) {
            if (!mesh && o.is<threepp::Mesh>()) {
                mesh = std::dynamic_pointer_cast<threepp::Mesh>(o.shared_from_this());
            }
        });
        return mesh;
    }

    // Unit directions towards a light above and below the quad's normal map
    // reading. For the base map these light the tilted normal at about 0.99
    // and 0.14 (Lambert); for the clearcoat they are the two mirror directions
    // of a view along -Z off the normal leaning up and the one leaning down.
    inline threepp::Vector3 lightAbove(bool clearcoat) {
        if (clearcoat) return threepp::Vector3(0, 2 * kTiltZ * kTiltY, 2 * kTiltZ * kTiltZ - 1).normalize();
        return threepp::Vector3(0, 1, 1).normalize();
    }

    inline threepp::Vector3 lightBelow(bool clearcoat) {
        auto d = lightAbove(clearcoat);
        d.y = -d.y;
        return d;
    }

}// namespace reliefquad

#endif//THREEPP_TESTS_RENDERERS_GLTF_RELIEF_QUAD_HPP
