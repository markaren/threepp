#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/animation/AnimationAction.hpp"
#include "threepp/animation/AnimationMixer.hpp"
#include "threepp/core/AttributeView.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/utils/Base64.hpp"
#include "threepp/utils/Log.hpp"

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;
namespace fs = std::filesystem;

namespace {

    // --- little-endian binary appenders -------------------------------------

    template<class T>
    void append(std::vector<uint8_t>& b, T v) {
        auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }

    // A growable BIN blob that keeps every block 4-byte aligned (glTF requires
    // bufferView offsets aligned to the component size; 4 covers everything here).
    struct Bin {
        std::vector<uint8_t> data;
        template<class T>
        size_t put(std::initializer_list<T> vs) {
            while (data.size() % 4) data.push_back(0);
            size_t off = data.size();
            for (T v : vs) append(data, v);
            return off;
        }
        size_t putBytes(const std::vector<uint8_t>& bytes) {
            while (data.size() % 4) data.push_back(0);
            size_t off = data.size();
            data.insert(data.end(), bytes.begin(), bytes.end());
            return off;
        }
    };

    // Assemble a GLB from a JSON string + a BIN buffer (buffer 0).
    std::vector<uint8_t> makeGlb(std::string json, const std::vector<uint8_t>& bin) {
        auto pad4 = [](size_t n) { return (4 - (n % 4)) % 4; };
        json.append(pad4(json.size()), ' ');
        std::vector<uint8_t> b = bin;
        b.insert(b.end(), pad4(b.size()), 0);

        std::vector<uint8_t> out;
        auto push32 = [&](uint32_t v) { append(out, v); };
        const uint32_t jsonLen = static_cast<uint32_t>(json.size());
        const uint32_t binLen = static_cast<uint32_t>(b.size());
        const uint32_t total = 12 + 8 + jsonLen + (binLen ? 8 + binLen : 0);

        push32(0x46546C67);// "glTF"
        push32(2);
        push32(total);
        push32(jsonLen);
        push32(0x4E4F534A);// "JSON"
        out.insert(out.end(), json.begin(), json.end());
        if (binLen) {
            push32(binLen);
            push32(0x004E4942);// "BIN\0"
            out.insert(out.end(), b.begin(), b.end());
        }
        return out;
    }

    int g_counter = 0;
    fs::path writeTempGlb(const std::vector<uint8_t>& bytes) {
        auto path = fs::temp_directory_path() /
                    ("threepp_gltf_test_" + std::to_string(g_counter++) + ".glb");
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        return path;
    }

    // Find the first Mesh in an object tree (depth-first).
    Mesh* firstMesh(Object3D* o) {
        if (auto* m = o->as<Mesh>()) return m;
        for (auto* c : o->children)
            if (auto* m = firstMesh(c)) return m;
        return nullptr;
    }

    void collectMeshes(Object3D* o, std::vector<Mesh*>& out) {
        if (auto* m = o->as<Mesh>()) out.push_back(m);
        for (auto* c : o->children) collectMeshes(c, out);
    }

    // A minimal valid 2x2 RGB PNG (used for the sampler-filter test).
    const std::vector<uint8_t> kPng2x2 = {
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
            0x73, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0xc0,
            0x00, 0xc2, 0x0c, 0xff, 0xff, 0xff, 0x67, 0x00, 0x00, 0x1e, 0xef, 0x04, 0xfc, 0x73, 0x1c, 0x53,
            0xcc, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};

    // A lossless 2x2 RGBA WebP: red, green / blue, white (row-major, top row first).
    const std::vector<uint8_t> kWebp2x2 = {
            0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50,
            0x56, 0x50, 0x38, 0x4c, 0x0e, 0x00, 0x00, 0x00, 0x2f, 0x01, 0x40, 0x00,
            0x00, 0x98, 0xff, 0xf9, 0x9f, 0xff, 0xfe, 0x87, 0xc2, 0x03};

}// namespace

TEST_CASE("GLTFLoader decodes attribute and index values") {
    Bin bin;
    // 3 float positions (a triangle) + 3 ushort indices
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 3.f, 0.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto geom = mesh->geometry();
    auto* pos = geom->getAttribute<float>("position");
    REQUIRE(pos);
    REQUIRE(pos->count() == 3);
    const auto& a = pos->array();
    CHECK(a[3] == 2.f);// vertex 1 x
    CHECK(a[7] == 3.f);// vertex 2 y
    REQUIRE(geom->hasIndex());
    const auto& idx = geom->getIndex()->array();
    REQUIRE(idx.size() == 3);
    CHECK(idx[0] == 0u);
    CHECK(idx[1] == 1u);
    CHECK(idx[2] == 2u);
}

TEST_CASE("GLTFLoader honours the normalized flag") {
    Bin bin;
    // POSITION: UNSIGNED_SHORT, normalized=false -> raw integer values
    size_t posOff = bin.put<uint16_t>({0, 0, 0, 100, 0, 0, 0, 65535, 0});
    // NORMAL: signed BYTE (5120), normalized=true -> v/127 clamped to [-1,1]
    size_t nrmOff = bin.put<int8_t>({0, 0, 127, 0, 0, -127, 127, 0, 0});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":18},
        {"buffer":0,"byteOffset":)" + std::to_string(nrmOff) + R"(,"byteLength":9}],
      "accessors":[
        {"bufferView":0,"componentType":5123,"normalized":false,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5120,"normalized":true,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto geom = mesh->geometry();

    const auto& pos = geom->getAttribute<float>("position")->array();
    // Non-normalized USHORT must be verbatim, NOT divided by 65535.
    CHECK(pos[3] == 100.f);  // vertex 1 x
    CHECK(pos[7] == 65535.f);// vertex 2 y

    const auto& nrm = geom->getAttribute<float>("normal")->array();
    // Signed BYTE normalized: 127->1, -127->-1, 0->0.
    CHECK(nrm[2] == 1.f);  // vertex 0 z
    CHECK(nrm[5] == -1.f); // vertex 1 z
    CHECK(nrm[6] == 1.f);  // vertex 2 x
    CHECK(nrm[0] == 0.f);  // vertex 0 x
}

TEST_CASE("GLTFLoader applies a sparse accessor overlay") {
    Bin bin;
    // Base POSITION: 3 float verts, all at y=0.
    size_t baseOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 2.f, 0.f, 0.f});
    // Sparse: replace index 1 with (1, 9, 0).
    size_t sIdxOff = bin.put<uint16_t>({1});
    size_t sValOff = bin.put<float>({1.f, 9.f, 0.f});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(baseOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(sIdxOff) + R"(,"byteLength":2},
        {"buffer":0,"byteOffset":)" + std::to_string(sValOff) + R"(,"byteLength":12}],
      "accessors":[{
        "bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
        "sparse":{"count":1,
          "indices":{"bufferView":1,"byteOffset":0,"componentType":5123},
          "values":{"bufferView":2,"byteOffset":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    const auto& pos = mesh->geometry()->getAttribute<float>("position")->array();
    // Vertex 0 and 2 untouched, vertex 1 overlaid.
    CHECK(pos[0] == 0.f);
    CHECK(pos[3] == 1.f);// vertex 1 x (overlaid)
    CHECK(pos[4] == 9.f);// vertex 1 y (overlaid)
    CHECK(pos[6] == 2.f);// vertex 2 x (base)
}

TEST_CASE("GLTFLoader rejects a truncated GLB cleanly") {
    Bin bin;
    bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    std::string json = R"({"asset":{"version":"2.0"},
      "buffers":[{"byteLength":36}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
      "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    auto glb = makeGlb(json, bin.data);

    SECTION("cut in half") {
        std::vector<uint8_t> truncated(glb.begin(), glb.begin() + glb.size() / 2);
        auto path = writeTempGlb(truncated);
        GLTFLoader loader;
        auto res = loader.load(path);// must not crash
        fs::remove(path);
        CHECK_FALSE(res.has_value());
    }

    SECTION("chunk length overruns file") {
        // Corrupt the JSON chunk length (bytes 12..15) to claim a huge size.
        auto corrupt = glb;
        uint32_t huge = 0x7FFFFFFF;
        std::memcpy(corrupt.data() + 12, &huge, 4);
        auto path = writeTempGlb(corrupt);
        GLTFLoader loader;
        auto res = loader.load(path);
        fs::remove(path);
        CHECK_FALSE(res.has_value());
    }
}

TEST_CASE("GLTFLoader builds independent graphs for scenes sharing a node") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
      "nodes":[{"name":"Shared","mesh":0},{"name":"OnlyB","mesh":0}],
      "scenes":[{"nodes":[0]},{"nodes":[0,1]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    REQUIRE(res->scenes.size() == 2);

    std::vector<Mesh*> a, b;
    collectMeshes(res->scenes[0].get(), a);
    collectMeshes(res->scenes[1].get(), b);

    // Scene A has the shared node; scene B has the shared node + its own.
    REQUIRE(a.size() == 1);
    REQUIRE(b.size() == 2);
    // The shared node's mesh object is distinct per scene (not reparented).
    for (auto* ma : a)
        for (auto* mb : b)
            CHECK(ma != mb);
    // ...but they share the cached geometry.
    CHECK(a[0]->geometry() == b[0]->geometry());
    // Two nodes on one mesh in the same scene: distinct Mesh objects, same geometry.
    CHECK(b[0] != b[1]);
    CHECK(b[0]->geometry() == b[1]->geometry());
}

TEST_CASE("GLTFLoader's animations move the nodes they target") {

    // One triangle mesh and one translation sampler, 0 -> (1, 2, 3) in a second.
    // `nodes` and `scene` are the glTF arrays; each channel targets one node,
    // and the loaded object with that node's "id" extra has to be what moves.
    const auto play = [](const std::string& nodes, const std::string& scene, const std::vector<int>& targets) {
        Bin bin;
        const size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
        const size_t timeOff = bin.put<float>({0.f, 1.f});
        const size_t valueOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 2.f, 3.f});

        std::string channels;
        for (const int node : targets) {
            if (!channels.empty()) channels += ",";
            channels += R"({"sampler":0,"target":{"node":)" + std::to_string(node) + R"(,"path":"translation"}})";
        }

        const std::string json = R"({
          "asset":{"version":"2.0"},
          "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
          "bufferViews":[
            {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
            {"buffer":0,"byteOffset":)" + std::to_string(timeOff) + R"(,"byteLength":8},
            {"buffer":0,"byteOffset":)" + std::to_string(valueOff) + R"(,"byteLength":24}],
          "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR"},
            {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]},
                    {"primitives":[{"attributes":{"POSITION":0}},{"attributes":{"POSITION":0}}]}],
          "animations":[{"samplers":[{"input":1,"output":2}],"channels":[)" + channels + R"(]}],
          "nodes":)" + nodes + R"(,
          "scenes":[)" + scene + R"(]
        })";

        auto path = writeTempGlb(makeGlb(json, bin.data));
        auto res = GLTFLoader().load(path);
        fs::remove(path);
        REQUIRE(res);
        REQUIRE(res->animations.size() == 1);

        AnimationMixer mixer(*res->scene);
        mixer.clipAction(res->animations.front())->play();
        mixer.update(0.5f);

        std::vector<int> moved;
        res->scene->traverse([&](Object3D& o) {
            if (std::abs(o.position.x - 0.5f) > 1e-3f) return;
            const auto id = o.userData.find("id");
            moved.push_back(id == o.userData.end() ? -1 : std::stoi(std::any_cast<std::string>(id->second)));
        });
        std::sort(moved.begin(), moved.end());
        CHECK(moved == targets);

        return res;
    };

    SECTION("a mesh that is the only child of a named node") {
        auto res = play(R"([{"name":"Rig","children":[1],"extras":{"id":0}},{"name":"Wheel","mesh":0,"extras":{"id":1}}])",
                        R"({"nodes":[0]})", {1});
        CHECK(firstMesh(res->scene.get())->name == "Wheel");
    }

    SECTION("that named node itself: the mesh still takes its name") {
        auto res = play(R"([{"name":"Rig","children":[1],"extras":{"id":0}},{"name":"Wheel","mesh":0,"extras":{"id":1}}])",
                        R"({"nodes":[0]})", {0});
        CHECK(firstMesh(res->scene.get())->name == "Rig");
    }

    SECTION("nodes that share a name") {
        play(R"([{"name":"Arm","mesh":0,"extras":{"id":0}},{"name":"Arm","mesh":0,"extras":{"id":1}},{"name":"Arm","extras":{"id":2}}])",
             R"({"nodes":[2,1,0]})", {0, 1});
    }

    SECTION("a numbered name that a multi-primitive mesh already uses") {
        play(R"([{"name":"Arm","mesh":1,"extras":{"id":0}},{"name":"Arm","mesh":0,"extras":{"id":1}}])",
             R"({"nodes":[0,1]})", {1});
    }

    SECTION("a node with the scene's name") {
        play(R"([{"name":"Hall","mesh":0,"extras":{"id":0}}])", R"({"name":"Hall","nodes":[0]})", {0});
    }

    SECTION("names no animation needs are left alone") {
        auto res = play(R"([{"name":"Bolt","mesh":0,"extras":{"id":0}},{"name":"Bolt","mesh":0,"extras":{"id":1}},{"name":"Arm","extras":{"id":2}}])",
                        R"({"nodes":[0,1,2]})", {2});
        std::vector<Mesh*> meshes;
        collectMeshes(res->scene.get(), meshes);
        REQUIRE(meshes.size() == 2);
        CHECK(meshes[0]->name == "Bolt");
        CHECK(meshes[1]->name == "Bolt");
    }
}

TEST_CASE("GLTFLoader maps a NEAREST sampler to Filter::Nearest") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});
    size_t pngOff = bin.putBytes(kPng2x2);

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},
        {"buffer":0,"byteOffset":)" + std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
      "images":[{"bufferView":3,"mimeType":"image/png"}],
      "samplers":[{"magFilter":9728,"minFilter":9728}],
      "textures":[{"source":0,"sampler":0}],
      "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto mat = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material());
    REQUIRE(mat);
    REQUIRE(mat->map);
    CHECK(mat->map->magFilter == Filter::Nearest);
    CHECK(mat->map->minFilter == Filter::Nearest);
    // A non-mipmap min filter disables mipmap generation.
    CHECK(mat->map->generateMipmaps == false);
}

// glTF's UV origin is the top-left corner, so its images are decoded top-down,
// and every texture the loader makes says so (Texture::flipY false): GLRenderer
// builds a normal map's frame along +v without vertex tangents, and needs to
// know that +v runs down these pictures. The copy KHR_texture_transform makes
// keeps the flag too.
TEST_CASE("GLTFLoader marks its textures decoded top-down") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});
    size_t pngOff = bin.putBytes(kPng2x2);

    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_texture_transform"],
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},
        {"buffer":0,"byteOffset":)" + std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
      "images":[{"bufferView":3,"mimeType":"image/png"}],
      "textures":[{"source":0}],
      "materials":[{
        "pbrMetallicRoughness":{"baseColorTexture":{"index":0}},
        "normalTexture":{"index":0,"scale":0.5,
                         "extensions":{"KHR_texture_transform":{"scale":[2,2]}}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    GLTFLoader loader;
    auto res = loader.load(makeGlb(json, bin.data));

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto mat = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material());
    REQUIRE(mat);
    REQUIRE(mat->map);
    REQUIRE(mat->normalMap);
    CHECK_FALSE(mat->map->flipY);
    CHECK_FALSE(mat->normalMap->flipY);
    CHECK(mat->normalMap != mat->map);// the transformed copy
    CHECK_THAT(mat->normalMap->repeat.x, Catch::Matchers::WithinAbs(2.f, 1e-6));
    // The scale is the document's, both axes: the renderer, not the
    // material, accounts for the row order.
    CHECK_THAT(mat->normalScale.x, Catch::Matchers::WithinAbs(0.5f, 1e-6));
    CHECK_THAT(mat->normalScale.y, Catch::Matchers::WithinAbs(0.5f, 1e-6));
}

// MSFT_texture_dds: the DDS stays block-compressed, and its rows keep the
// top-down order the file stores them in (glTF's UV origin is the top-left),
// where DDSLoader on its own flips them for the bottom-up convention.
TEST_CASE("GLTFLoader reads a block-compressed image from MSFT_texture_dds") {
    // 4x8 DXT1: two block rows, told apart by their bytes.
    std::vector<uint8_t> dds(4 + 124, 0);
    auto put32 = [&dds](size_t offset, uint32_t v) { std::memcpy(dds.data() + offset, &v, 4); };
    put32(0, 0x20534444u);// "DDS "
    put32(4, 124);
    put32(12, 8);// height
    put32(16, 4);// width
    put32(28, 1);
    put32(76, 32);
    put32(80, 0x00000004u);// DDPF_FOURCC
    put32(84, 0x31545844u);// "DXT1"
    const std::vector<uint8_t> top{1, 0, 2, 0, 0x00, 0x55, 0xAA, 0xFF};
    const std::vector<uint8_t> bottom{3, 0, 4, 0, 0x1B, 0x1B, 0x1B, 0x1B};
    dds.insert(dds.end(), top.begin(), top.end());
    dds.insert(dds.end(), bottom.begin(), bottom.end());

    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t ddsOff = bin.putBytes(dds);

    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["MSFT_texture_dds"],
      "extensionsRequired":["MSFT_texture_dds"],
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
        {"buffer":0,"byteOffset":)" + std::to_string(ddsOff) + R"(,"byteLength":)" + std::to_string(dds.size()) + R"(}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"}],
      "images":[{"bufferView":2,"mimeType":"image/vnd-ms.dds"}],
      "samplers":[{"minFilter":9987}],
      "textures":[{"sampler":0,"extensions":{"MSFT_texture_dds":{"source":0}}}],
      "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"material":0}]}],
      "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto mat = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material());
    REQUIRE(mat);
    REQUIRE(mat->map);
    const auto& img = mat->map->image();
    CHECK(img.compressedFormat.has_value());
    CHECK(img.width() == 4);
    CHECK(img.height() == 8);
    const auto& data = img.data();
    REQUIRE(data.size() == 16);
    CHECK(std::vector<uint8_t>(data.begin(), data.begin() + 8) == top);
    CHECK(mat->map->colorSpace == ColorSpace::sRGB);
    // A mipmap filter must not ask for mips the compressed blocks cannot make.
    CHECK(mat->map->generateMipmaps == false);
    CHECK_FALSE(mat->map->flipY);
}

// EXT_texture_webp keeps the image index INSIDE the extension, and an asset that
// lists the extension as required has no top-level `source` at all. Read only from
// the top level, such a texture had no image and the model came up untextured
// without a word (Khronos sample SheenWoodLeatherSofa: a plain white sofa on every
// backend). ImageLoader has decoded WebP since the splat work; the loader just never
// looked where the index is.
TEST_CASE("GLTFLoader reads a texture's image from EXT_texture_webp") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});
    size_t webpOff = bin.putBytes(kWebp2x2);
    size_t pngOff = bin.putBytes(kPng2x2);

    // Texture 0: the extension alone, as a file that REQUIRES it is written.
    // Texture 1: the extension beside a PNG fallback; the WebP one must win.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["EXT_texture_webp"],
      "extensionsRequired":["EXT_texture_webp"],
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},
        {"buffer":0,"byteOffset":)" + std::to_string(webpOff) + R"(,"byteLength":)" + std::to_string(kWebp2x2.size()) + R"(},
        {"buffer":0,"byteOffset":)" + std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
      "images":[{"bufferView":3,"mimeType":"image/webp"},{"bufferView":4,"mimeType":"image/png"}],
      "textures":[
        {"extensions":{"EXT_texture_webp":{"source":0}}},
        {"source":1,"extensions":{"EXT_texture_webp":{"source":0}}}],
      "materials":[
        {"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},
        {"pbrMetallicRoughness":{"baseColorTexture":{"index":1}}}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":1}]}],
      "nodes":[{"mesh":0},{"mesh":1}],
      "scenes":[{"nodes":[0,1]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 2);

    for (auto* mesh : meshes) {
        auto mat = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material());
        REQUIRE(mat);
        REQUIRE(mat->map);
        const auto& img = mat->map->image();
        REQUIRE(img.width() == 2);
        REQUIRE(img.height() == 2);
        // Decoded as RGBA. Both images start with a red texel; they differ in the
        // LAST one, white in the WebP and yellow in the PNG fallback, so its blue
        // channel pins WHICH of the two images texture 1 took.
        const auto& px = img.data<unsigned char>();
        REQUIRE(px.size() == 16);
        CHECK(px[0] == 255);
        CHECK(px[1] == 0);
        CHECK(px[2] == 0);
        CHECK(px[3 * 4 + 2] == 255);
    }
}

TEST_CASE("GLTFLoader does not include an unreachable node's mesh") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});

    // Node 1 ("NoReach") carries a mesh but is in no scene and is no node's child.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
      "nodes":[{"name":"Reach","mesh":0},{"name":"NoReach","mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 1);
    CHECK(meshes[0]->name != "NoReach");
}

TEST_CASE("GLTFLoader creates a SpotLight with nested spot cone angles") {
    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_lights_punctual"],
      "extensions":{"KHR_lights_punctual":{"lights":[
        {"name":"MySpot","type":"spot","intensity":5.0,"range":20.0,
         "spot":{"innerConeAngle":0.2,"outerConeAngle":0.6}},
        {"name":"MyPoint","type":"point","intensity":2.0}]}},
      "nodes":[
        {"name":"spotNode","extensions":{"KHR_lights_punctual":{"light":0}}},
        {"name":"pointNode","extensions":{"KHR_lights_punctual":{"light":1}}}],
      "scenes":[{"nodes":[0,1]}]
    })";

    auto path = writeTempGlb(makeGlb(json, {}));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    SpotLight* spot = nullptr;
    PointLight* point = nullptr;
    res->scene->traverse([&](Object3D& o) {
        if (auto* s = o.as<SpotLight>()) spot = s;
        else if (auto* p = o.as<PointLight>()) point = p;
    });

    REQUIRE(spot);
    CHECK(spot->name == "MySpot");
    CHECK(spot->distance == 20.0f);
    CHECK(spot->angle == 0.6f);
    CHECK_THAT(spot->penumbra, Catch::Matchers::WithinAbs(1.f - 0.2f / 0.6f, 1e-5));

    REQUIRE(point);
    CHECK(point->name == "MyPoint");
}

TEST_CASE("GLTFLoader aims directional and spot lights down their node's -Z") {
    // KHR_lights_punctual: the light shines along the node's local -Z. Both nodes are
    // moved off the origin and turned -90 degrees about X, so -Z points straight down;
    // a light aimed at the world origin (the default target) would point elsewhere.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_lights_punctual"],
      "extensions":{"KHR_lights_punctual":{"lights":[
        {"name":"Sun","type":"directional","intensity":3.0},
        {"name":"Spot","type":"spot","intensity":5.0,"spot":{"outerConeAngle":0.5}}]}},
      "nodes":[
        {"name":"sunNode","translation":[3,5,-2],"rotation":[-0.70710678,0,0,0.70710678],
         "extensions":{"KHR_lights_punctual":{"light":0}}},
        {"name":"spotNode","translation":[-4,2,6],"rotation":[-0.70710678,0,0,0.70710678],
         "extensions":{"KHR_lights_punctual":{"light":1}}}],
      "scenes":[{"nodes":[0,1]}]
    })";

    auto path = writeTempGlb(makeGlb(json, {}));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    res->scene->updateMatrixWorld(true);
    DirectionalLight* sun = nullptr;
    SpotLight* spot = nullptr;
    res->scene->traverse([&](Object3D& o) {
        if (auto* d = o.as<DirectionalLight>()) sun = d;
        else if (auto* s = o.as<SpotLight>()) spot = s;
    });
    REQUIRE(sun);
    REQUIRE(spot);

    const auto aim = [](const Object3D& light, const Object3D& target) {
        Vector3 from, to;
        from.setFromMatrixPosition(*light.matrixWorld);
        to.setFromMatrixPosition(*target.matrixWorld);
        return (to - from).normalize();
    };
    for (const Vector3& d : {aim(*sun, sun->target()), aim(*spot, spot->target())}) {
        CHECK_THAT(d.x, Catch::Matchers::WithinAbs(0.0, 1e-5));
        CHECK_THAT(d.y, Catch::Matchers::WithinAbs(-1.0, 1e-5));
        CHECK_THAT(d.z, Catch::Matchers::WithinAbs(0.0, 1e-5));
    }
}

TEST_CASE("GLTFLoader puts directional and spot lights at their node's origin") {
    // KHR_lights_punctual: a light sits at its node's origin. DirectionalLight and
    // SpotLight are constructed one unit up (+Y), as in three.js, whose loader moves
    // them back to (0, 0, 0). The nodes are turned and scaled, so a leftover offset
    // would show as a shift along world -Z of the node's scale.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_lights_punctual"],
      "extensions":{"KHR_lights_punctual":{"lights":[
        {"name":"Sun","type":"directional","intensity":3.0},
        {"name":"Spot","type":"spot","intensity":5.0,"spot":{"outerConeAngle":0.5}},
        {"name":"Bulb","type":"point","intensity":1.0}]}},
      "nodes":[
        {"name":"sunNode","translation":[3,5,-2],"rotation":[-0.70710678,0,0,0.70710678],
         "scale":[2,2,2],"extensions":{"KHR_lights_punctual":{"light":0}}},
        {"name":"spotNode","translation":[-4,2,6],"rotation":[-0.70710678,0,0,0.70710678],
         "extensions":{"KHR_lights_punctual":{"light":1}}},
        {"name":"bulbNode","translation":[1,2,3],
         "extensions":{"KHR_lights_punctual":{"light":2}}}],
      "scenes":[{"nodes":[0,1,2]}]
    })";

    auto path = writeTempGlb(makeGlb(json, {}));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    res->scene->updateMatrixWorld(true);
    DirectionalLight* sun = nullptr;
    SpotLight* spot = nullptr;
    PointLight* bulb = nullptr;
    res->scene->traverse([&](Object3D& o) {
        if (auto* d = o.as<DirectionalLight>()) sun = d;
        else if (auto* s = o.as<SpotLight>()) spot = s;
        else if (auto* p = o.as<PointLight>()) bulb = p;
    });
    REQUIRE(sun);
    REQUIRE(spot);
    REQUIRE(bulb);

    const auto checkWorldPosition = [](const Object3D& light, const Vector3& expected) {
        Vector3 at;
        at.setFromMatrixPosition(*light.matrixWorld);
        INFO(light.name << " at (" << at.x << ", " << at.y << ", " << at.z << ")");
        CHECK_THAT(at.x, Catch::Matchers::WithinAbs(expected.x, 1e-5));
        CHECK_THAT(at.y, Catch::Matchers::WithinAbs(expected.y, 1e-5));
        CHECK_THAT(at.z, Catch::Matchers::WithinAbs(expected.z, 1e-5));
    };
    checkWorldPosition(*sun, {3, 5, -2});
    checkWorldPosition(*spot, {-4, 2, 6});
    checkWorldPosition(*bulb, {1, 2, 3});

    // The target stays a unit step down the node's -Z, here straight down; the sun's
    // node is scaled by 2, so its step is 2.
    checkWorldPosition(sun->target(), {3, 3, -2});
    checkWorldPosition(spot->target(), {-4, 1, 6});
}

TEST_CASE("GLTFLoader preserves normalized uint8 COLOR_0 as a narrow attribute") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t colOff = bin.putBytes({255, 0, 0, 0, 255, 0, 128, 128, 128});// u8 RGB per vertex

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(colOff) + R"(,"byteLength":9}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5121,"normalized":true,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1}}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto geom = mesh->geometry();

    const auto* col = geom->getAttribute("color");
    REQUIRE(col);
    CHECK(col->type() == AttributeType::UInt8);
    CHECK(col->normalized());
    CHECK(col->itemSize() == 3);
    CHECK(col->count() == 3);
    CHECK(col->byteLength() == 9);// was 36 as widened float

    // Raw stored bytes, denormalized on read through the view.
    FloatAttributeView view(col);
    CHECK(view[0] == 1.f);
    CHECK(view[1] == 0.f);
    CHECK(view[4] == 1.f);
    CHECK(std::abs(view[6] - 128.f / 255.f) < 1e-6f);
}

TEST_CASE("GLTFLoader widens COLOR_0 when preserveNarrowAttributes is off") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t colOff = bin.put<uint16_t>({65535, 0, 0, 0, 65535, 0, 0, 0, 65535});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(colOff) + R"(,"byteLength":18}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1}}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));

    GLTFLoader narrow;
    auto resNarrow = narrow.load(path);

    GLTFLoader wide;
    wide.preserveNarrowAttributes = false;
    auto resWide = wide.load(path);
    fs::remove(path);

    REQUIRE(resNarrow);
    REQUIRE(resWide);

    const auto* colNarrow = firstMesh(resNarrow->scene.get())->geometry()->getAttribute("color");
    REQUIRE(colNarrow);
    CHECK(colNarrow->type() == AttributeType::UInt16);
    CHECK(colNarrow->normalized());

    // Opt-out restores the old behaviour: denormalized floats.
    auto* colWide = firstMesh(resWide->scene.get())->geometry()->getAttribute<float>("color");
    REQUIRE(colWide);
    CHECK_FALSE(colWide->normalized());
    CHECK(colWide->array()[0] == 1.f);
    CHECK(colWide->array()[4] == 1.f);
}

// COLOR_0 multiplies the base colour (glTF 2.0, 3.7.2.1). vertexColors is a
// material switch, so the primitives with COLOR_0 share one copy of their
// material with the switch on; a primitive without it keeps the original.
TEST_CASE("GLTFLoader turns vertexColors on for the primitives that carry COLOR_0") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t colOff = bin.putBytes({255, 0, 0, 0, 255, 0, 128, 128, 128});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(colOff) + R"(,"byteLength":9}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5121,"normalized":true,"count":3,"type":"VEC3"}],
      "materials":[{"name":"m","pbrMetallicRoughness":{"baseColorFactor":[0.5,0.25,0.125,1.0]}}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1},"material":0}]}],
      "nodes":[{"mesh":0},{"mesh":1},{"mesh":2}],
      "scenes":[{"nodes":[0,1,2]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 3);

    auto coloured = meshes[0]->material();
    auto plain = meshes[1]->material();
    CHECK(coloured->vertexColors);
    CHECK_FALSE(plain->vertexColors);
    CHECK(coloured != plain);
    CHECK(meshes[2]->material() == coloured);

    auto* std0 = coloured->as<MeshStandardMaterial>();
    auto* std1 = plain->as<MeshStandardMaterial>();
    REQUIRE(std0);
    REQUIRE(std1);
    CHECK(std0->color.r == std1->color.r);
    CHECK(std0->color.g == std1->color.g);
    CHECK(std0->color.b == std1->color.b);
    CHECK(std0->name == "m");
}

// OpenCASCADE's RWGltf_CafWriter emits {"POSITION":-1,"indices":-1} primitives
// for faces it failed to triangulate. Those must not sink the whole document.
TEST_CASE("GLTFLoader skips primitives with out-of-range accessors") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});

    // Mesh 0: one good primitive plus a degenerate one. Mesh 1: nothing but
    // degenerate primitives, which must still yield an (empty) Group.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],
      "meshes":[
        {"name":"Solid","primitives":[
          {"attributes":{"POSITION":0},"indices":1,"mode":4},
          {"attributes":{"POSITION":-1},"indices":-1,"mode":4}]},
        {"name":"BadFace","primitives":[
          {"attributes":{"POSITION":-1},"indices":-1,"mode":4}]}],
      "nodes":[{"mesh":0},{"mesh":1}],
      "scenes":[{"nodes":[0,1]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 1);

    // The survivor is the valid primitive, decoded intact.
    auto geom = meshes[0]->geometry();
    REQUIRE(geom->getAttribute<float>("position")->count() == 3);
    REQUIRE(geom->hasIndex());
    CHECK(geom->getIndex()->array().size() == 3);
}

// Morph support is a material switch here, as in three.js r129, so the loader
// turns it on for the materials of the primitives that have targets, their
// variant materials included.
TEST_CASE("GLTFLoader turns morph targets on for the materials of primitives that have them") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t movedOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t turnedOff = bin.put<float>({0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "extensionsUsed":["KHR_materials_variants"],
      "extensions":{"KHR_materials_variants":{"variants":[{"name":"other"}]}},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(movedOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(turnedOff) + R"(,"byteLength":36}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":2,"componentType":5126,"count":3,"type":"VEC3"}],
      "materials":[{"name":"both"},{"name":"still"},{"name":"positions"},{"name":"variant"}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1,"NORMAL":2}],"material":0,
          "extensions":{"KHR_materials_variants":{"mappings":[{"material":3,"variants":[0]}]}}}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":1}]},
        {"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}],"material":2}]},
        {"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],
      "nodes":[{"mesh":0},{"mesh":1},{"mesh":2},{"mesh":3}],
      "scenes":[{"nodes":[0,1,2,3]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 4);

    const auto morphs = [](const std::shared_ptr<Material>& material) {
        auto* m = material->as<MaterialWithMorphTargets>();
        return m && m->morphTargets;
    };
    const auto morphsNormals = [](const std::shared_ptr<Material>& material) {
        auto* m = material->as<MaterialWithMorphTargets>();
        return m && m->morphNormals;
    };

    CHECK(morphs(meshes[0]->material()));
    CHECK(morphsNormals(meshes[0]->material()));
    CHECK_FALSE(morphs(meshes[1]->material()));
    CHECK_FALSE(morphsNormals(meshes[1]->material()));
    CHECK(morphs(meshes[2]->material()));
    CHECK_FALSE(morphsNormals(meshes[2]->material()));
    CHECK(morphs(meshes[3]->material()));// the default material

    REQUIRE(res->variants.table.contains("other"));
    const auto& variant = res->variants.table.at("other");
    REQUIRE(variant.size() == 1);
    REQUIRE(variant[0].material->name == "variant");
    CHECK(morphs(variant[0].material));
    CHECK(morphsNormals(variant[0].material));
}

TEST_CASE("GLTFLoader loads from memory") {
    Bin bin;
    bin.put<float>({0.f, 0.f, 0.f, 2.f, 0.f, 0.f, 0.f, 3.f, 0.f});

    // `buffer0` is spliced in as buffer 0's definition, so the same document
    // can carry its bytes in the GLB BIN chunk, a data: URI or an external file.
    auto makeJson = [&](const std::string& buffer0) {
        return R"({
          "asset":{"version":"2.0"},
          "buffers":[{)" + buffer0 + R"("byteLength":36}],
          "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
          "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
          "nodes":[{"mesh":0}],
          "scenes":[{"nodes":[0]}]
        })";
    };
    auto toBytes = [](const std::string& s) { return std::vector<uint8_t>(s.begin(), s.end()); };

    auto checkTriangle = [](const std::optional<GLTFResult>& res) {
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        auto* pos = mesh->geometry()->getAttribute<float>("position");
        REQUIRE(pos);
        REQUIRE(pos->count() == 3);
        CHECK(pos->array()[3] == 2.f);// vertex 1 x
        CHECK(pos->array()[7] == 3.f);// vertex 2 y
    };

    GLTFLoader loader;

    SECTION("GLB bytes") {
        checkTriangle(loader.load(makeGlb(makeJson(""), bin.data)));
    }

    SECTION(".gltf JSON with a data: URI buffer") {
        static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string b64;// 36 bytes, a multiple of 3, so no padding to handle
        for (size_t i = 0; i < bin.data.size(); i += 3) {
            const uint32_t v = (bin.data[i] << 16) | (bin.data[i + 1] << 8) | bin.data[i + 2];
            for (int s = 18; s >= 0; s -= 6) b64 += tbl[(v >> s) & 63];
        }
        checkTriangle(loader.load(toBytes(makeJson(
                R"("uri":"data:application/octet-stream;base64,)" + b64 + R"(",)"))));
    }

    SECTION("external buffer is resolved against basePath") {
        const auto dir = fs::temp_directory_path();
        const std::string binName = "threepp_gltf_test_mem_" + std::to_string(g_counter++) + ".bin";
        {
            std::ofstream out(dir / binName, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bin.data.data()),
                      static_cast<std::streamsize>(bin.data.size()));
        }
        auto res = loader.load(toBytes(makeJson(R"("uri":")" + binName + R"(",)")), dir);
        fs::remove(dir / binName);
        checkTriangle(res);
    }

    SECTION("garbage is rejected cleanly") {
        CHECK_FALSE(loader.load(toBytes("not a gltf")).has_value());
        CHECK_FALSE(loader.load(std::vector<uint8_t>{}).has_value());
    }
}

TEST_CASE("GLTFLoader recognises a GLB by content, not by file extension") {
    Bin bin;
    bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    std::string json = R"({"asset":{"version":"2.0"},
      "buffers":[{"byteLength":36}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
      "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";

    auto glbPath = writeTempGlb(makeGlb(json, bin.data));
    auto path = glbPath;
    path.replace_extension(".bin");
    fs::rename(glbPath, path);

    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    CHECK(firstMesh(res->scene.get()) != nullptr);
}

namespace {

    // A triangle whose bufferView/accessor/primitive JSON the caller edits.
    struct TriangleDoc {
        Bin bin;
        size_t posOff, idxOff;
        TriangleDoc(std::initializer_list<uint16_t> indices) {
            posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
            idxOff = bin.put<uint16_t>(indices);
            idxCount = indices.size();
        }
        size_t idxCount;
        std::string json(const std::string& posView, const std::string& extra = "",
                         const std::string& material = "") const {
            return R"({
              "asset":{"version":"2.0"},
              "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
              "bufferViews":[
                )" + posView + R"(,
                {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":)" +
                   std::to_string(idxCount * 2) + R"(}],
              "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
                {"bufferView":1,"componentType":5123,"count":)" + std::to_string(idxCount) + R"(,"type":"SCALAR"}],
              )" + extra + R"(
              "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1)" + material + R"(}]}],
              "nodes":[{"mesh":0}],
              "scenes":[{"nodes":[0]}]
            })";
        }
        std::string goodPosView() const {
            return R"({"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36})";
        }
    };

}// namespace

TEST_CASE("GLTFLoader refuses offsets, strides and buffer indices that leave the buffer") {
    TriangleDoc doc({0, 1, 2});
    GLTFLoader loader;

    SECTION("a negative byteOffset does not wrap back into range") {
        // -1000 as a size_t plus a 36-byte span sums to a small number again.
        auto res = loader.load(makeGlb(doc.json(R"({"buffer":0,"byteOffset":-1000,"byteLength":36})"), doc.bin.data));
        CHECK_FALSE(res.has_value());
    }
    SECTION("a byteStride that overflows the span") {
        auto res = loader.load(makeGlb(
                doc.json(R"({"buffer":0,"byteOffset":0,"byteStride":9223372036854775808})"), doc.bin.data));
        CHECK_FALSE(res.has_value());
    }
    SECTION("a negative buffer index") {
        auto res = loader.load(makeGlb(doc.json(R"({"buffer":-1,"byteOffset":0,"byteLength":36})"), doc.bin.data));
        CHECK_FALSE(res.has_value());
    }
    SECTION("a bufferView longer than its buffer") {
        auto res = loader.load(makeGlb(doc.json(R"({"buffer":0,"byteOffset":0,"byteLength":100000000})"), doc.bin.data));
        CHECK_FALSE(res.has_value());
    }
    SECTION("the well-formed document still loads") {
        auto res = loader.load(makeGlb(doc.json(doc.goodPosView()), doc.bin.data));
        REQUIRE(res);
        REQUIRE(firstMesh(res->scene.get()));
    }
}

TEST_CASE("GLTFLoader does not copy an image bufferView past its buffer") {
    TriangleDoc doc({0, 1, 2});
    // bufferView 2 claims 100 MB of image in a buffer of a few dozen bytes.
    std::string json = doc.json(doc.goodPosView() + R"(,{"buffer":0,"byteOffset":0,"byteLength":100000000})");
    // the helper puts the index view second; the image view was appended first, so swap accessor 1 to view 2
    const std::string from = R"({"bufferView":1,"componentType":5123)";
    json.replace(json.find(from), from.size(), R"({"bufferView":2,"componentType":5123)");
    const std::string mesh = R"("meshes")";
    json.insert(json.find(mesh),
                R"("images":[{"bufferView":1,"mimeType":"image/png"}],"textures":[{"source":0}],
                   "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],)");
    const std::string prim = R"("indices":1)";
    json.replace(json.find(prim), prim.size(), R"("indices":1,"material":0)");

    GLTFLoader loader;
    std::optional<GLTFResult> res;
    REQUIRE_NOTHROW(res = loader.load(makeGlb(json, doc.bin.data)));
    CHECK_FALSE(res.has_value());
}

TEST_CASE("GLTFLoader checks index values against the vertex count") {
    GLTFLoader loader;

    SECTION("an index past the last vertex drops the primitive") {
        TriangleDoc doc({0, 1, 60000});// no NORMAL: computeVertexNormals would write at 60000
        auto res = loader.load(makeGlb(doc.json(doc.goodPosView()), doc.bin.data));
        REQUIRE(res);
        std::vector<Mesh*> meshes;
        collectMeshes(res->scene.get(), meshes);
        CHECK(meshes.empty());
    }
    SECTION("a trailing partial triangle is dropped, the whole ones stay") {
        TriangleDoc doc({0, 1, 2, 0});
        auto res = loader.load(makeGlb(doc.json(doc.goodPosView()), doc.bin.data));
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        CHECK(mesh->geometry()->getIndex()->array().size() == 3);
        CHECK(mesh->geometry()->getAttribute<float>("normal"));
    }
}

namespace {

    // What the loader tells its user while this object lives: the warnings and
    // errors it logs, as text.
    struct LogCapture {
        std::vector<std::string> messages;

        LogCapture() {
            log::setSink([this](const log::Record& record) {
                if (record.level >= log::Level::Warn) messages.emplace_back(record.message);
            });
        }
        ~LogCapture() { log::setSink({}); }

        [[nodiscard]] bool mentions(const std::string& text) const {
            for (const auto& message : messages)
                if (message.find(text) != std::string::npos) return true;
            return false;
        }
    };

}// namespace

// A primitive that is Draco-compressed keeps its attributes in the extension and
// gives its accessors no bufferView, so a reader that ignores the extension builds
// zero-filled geometry and says nothing. A file lists what it cannot be read
// without under extensionsRequired.
TEST_CASE("GLTFLoader refuses a file that requires an extension it does not implement") {
    TriangleDoc doc({0, 1, 2});
    GLTFLoader loader;

    SECTION("an extension the loader does not implement") {
        LogCapture log;
        const auto json = doc.json(doc.goodPosView(), R"("extensionsUsed":["KHR_draco_mesh_compression"],
                                                         "extensionsRequired":["KHR_draco_mesh_compression"],)");
        auto res = loader.load(makeGlb(json, doc.bin.data));
        CHECK_FALSE(res.has_value());
        CHECK(log.mentions("KHR_draco_mesh_compression"));
    }

    SECTION("only the ones it does not implement are named") {
        LogCapture log;
        const auto json = doc.json(doc.goodPosView(), R"("extensionsRequired":["KHR_texture_transform","KHR_draco_mesh_compression"],)");
        auto res = loader.load(makeGlb(json, doc.bin.data));
        CHECK_FALSE(res.has_value());
        CHECK(log.mentions("KHR_draco_mesh_compression"));
        CHECK_FALSE(log.mentions("KHR_texture_transform"));
    }

    // A missing material or texture extension costs a look, not the model.
    SECTION("a material or texture extension it does not implement is named and the file loads") {
        LogCapture log;
        const auto json = doc.json(doc.goodPosView(), R"("extensionsRequired":["KHR_materials_pbrSpecularGlossiness","KHR_texture_basisu"],)");
        auto res = loader.load(makeGlb(json, doc.bin.data));
        CHECK(res.has_value());
        CHECK(log.mentions("KHR_materials_pbrSpecularGlossiness"));
        CHECK(log.mentions("KHR_texture_basisu"));
    }

    SECTION("an extension that is only used, not required, still loads") {
        const auto json = doc.json(doc.goodPosView(), R"("extensionsUsed":["EXT_something_unknown"],)");
        auto res = loader.load(makeGlb(json, doc.bin.data));
        CHECK(res.has_value());
    }

    SECTION("extensions it implements may be required") {
        const auto json = doc.json(doc.goodPosView(),
                                   R"("extensionsRequired":["KHR_texture_transform","KHR_mesh_quantization",
                                                            "KHR_materials_unlit","EXT_meshopt_compression",
                                                            "KHR_lights_punctual","EXT_texture_webp"],)");
        auto res = loader.load(makeGlb(json, doc.bin.data));
        CHECK(res.has_value());
    }
}

// One image file that is not there used to take the whole model with it: the
// exception went to the top of the load, which returned nothing.
TEST_CASE("GLTFLoader loads a model whose external image is missing without that texture") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});
    size_t pngOff = bin.putBytes(kPng2x2);

    // Material 0 names a file that does not exist, material 1 an image inside the
    // file: the second must still come up textured.
    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[
        {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
        {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
        {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},
        {"buffer":0,"byteOffset":)" + std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(}],
      "accessors":[
        {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
        {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
        {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
      "images":[{"uri":"threepp_gltf_no_such_image.png"},{"bufferView":3,"mimeType":"image/png"}],
      "textures":[{"source":0},{"source":1}],
      "materials":[
        {"name":"missing","pbrMetallicRoughness":{"baseColorTexture":{"index":0}}},
        {"name":"present","pbrMetallicRoughness":{"baseColorTexture":{"index":1}}}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":1}]}],
      "nodes":[{"mesh":0},{"mesh":1}],
      "scenes":[{"nodes":[0,1]}]
    })";

    LogCapture log;
    GLTFLoader loader;
    auto res = loader.load(makeGlb(json, bin.data), fs::temp_directory_path());

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 2);

    auto missing = std::dynamic_pointer_cast<MeshStandardMaterial>(meshes[0]->material());
    auto present = std::dynamic_pointer_cast<MeshStandardMaterial>(meshes[1]->material());
    REQUIRE(missing);
    REQUIRE(present);
    CHECK(missing->map == nullptr);
    CHECK(present->map != nullptr);
    // the user is told which file it was
    CHECK(log.mentions("threepp_gltf_no_such_image.png"));
}

TEST_CASE("GLTFLoader opens files whose names have letters outside ASCII") {

    // The document is UTF-8 and percent-encodes what it likes: the buffer's
    // name is encoded here, the image's is not.
    const auto dir = fs::temp_directory_path() / "threepp_gltf_names";
    fs::create_directories(dir);
    const auto write = [&](const fs::path& name, const std::vector<uint8_t>& bytes) {
        std::ofstream out(dir / name, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    };

    Bin bin;
    bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    write(fs::path(u8"b\u00f8lge.bin"), bin.data);
    write(fs::path(u8"fj\u00e6re.png"), kPng2x2);

    const std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":36,"uri":"b%C3%B8lge.bin"}],
      "bufferViews":[{"buffer":0,"byteLength":36}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
      "images":[{"uri":"fj)" "\xc3\xa6" R"(re.png"}],
      "textures":[{"source":0}],
      "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
      "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
      "nodes":[{"mesh":0}],
      "scenes":[{"nodes":[0]}]
    })";
    write("scene.gltf", {json.begin(), json.end()});

    auto res = GLTFLoader().load(dir / "scene.gltf");
    REQUIRE(res);
    auto* mesh = firstMesh(res->scene.get());
    REQUIRE(mesh);
    auto material = std::dynamic_pointer_cast<MeshStandardMaterial>(mesh->material());
    REQUIRE(material);
    CHECK(material->map != nullptr);
}

// A hair-card material (MaterialWithHair) says so in its extras: "threepp_hair",
// 0..1, what Blender's exporter writes from a custom property of that name. A
// value past 1 is clamped, a material without it is not hair, and a clone keeps it.
TEST_CASE("GLTFLoader reads a material's threepp_hair extra") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[{"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
      "materials":[
        {"name":"hair","extras":{"threepp_hair":1.0}},
        {"name":"over","extras":{"threepp_hair":2.5,"note":"x"}},
        {"name":"skin","extras":{"note":"x"}}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0},"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":1}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":2}]}],
      "nodes":[{"mesh":0},{"mesh":1},{"mesh":2}],
      "scenes":[{"nodes":[0,1,2]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 3);
    auto* hair = meshes[0]->material()->as<MeshStandardMaterial>();
    auto* over = meshes[1]->material()->as<MeshStandardMaterial>();
    auto* skin = meshes[2]->material()->as<MeshStandardMaterial>();
    REQUIRE(hair);
    REQUIRE(over);
    REQUIRE(skin);
    CHECK(hair->hair == 1.f);
    CHECK(over->hair == 1.f);
    CHECK(skin->hair == 0.f);
    auto copy = hair->clone();
    REQUIRE(copy->as<MeshStandardMaterial>());
    CHECK(copy->as<MeshStandardMaterial>()->hair == 1.f);
}

// A skin material (MaterialWithSkin) says so in its extras: "threepp_skin", 0..1,
// and optionally "threepp_skin_scatter", the profile's scale. Values past the ends
// are clamped, a material without them is not skin (scale 1), a clone keeps both,
// and a material that is hair keeps its skin value (the Vulkan renderer shades it
// as hair).
TEST_CASE("GLTFLoader reads a material's threepp_skin extras") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});

    std::string json = R"({
      "asset":{"version":"2.0"},
      "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
      "bufferViews":[{"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
      "materials":[
        {"name":"face","extras":{"threepp_skin":1.0}},
        {"name":"wide","extras":{"threepp_skin":0.5,"threepp_skin_scatter":2.0}},
        {"name":"over","extras":{"threepp_skin":3.0,"threepp_skin_scatter":50.0}},
        {"name":"under","extras":{"threepp_skin":-1.0,"threepp_skin_scatter":0.0}},
        {"name":"cloth","extras":{"note":"x"}},
        {"name":"both","extras":{"threepp_skin":1.0,"threepp_hair":1.0}}],
      "meshes":[
        {"primitives":[{"attributes":{"POSITION":0},"material":0}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":1}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":2}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":3}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":4}]},
        {"primitives":[{"attributes":{"POSITION":0},"material":5}]}],
      "nodes":[{"mesh":0},{"mesh":1},{"mesh":2},{"mesh":3},{"mesh":4},{"mesh":5}],
      "scenes":[{"nodes":[0,1,2,3,4,5]}]
    })";

    auto path = writeTempGlb(makeGlb(json, bin.data));
    GLTFLoader loader;
    auto res = loader.load(path);
    fs::remove(path);

    REQUIRE(res);
    std::vector<Mesh*> meshes;
    collectMeshes(res->scene.get(), meshes);
    REQUIRE(meshes.size() == 6);
    std::vector<MeshStandardMaterial*> m;
    for (auto* mesh : meshes) {
        m.push_back(mesh->material()->as<MeshStandardMaterial>());
        REQUIRE(m.back());
    }
    CHECK(m[0]->skin == 1.f);
    CHECK(m[0]->skinScatter == 1.f);
    CHECK(m[1]->skin == 0.5f);
    CHECK(m[1]->skinScatter == 2.f);
    CHECK(m[2]->skin == 1.f);
    CHECK(m[2]->skinScatter == 10.f);
    CHECK(m[3]->skin == 0.f);
    CHECK_THAT(m[3]->skinScatter, Catch::Matchers::WithinAbs(0.1f, 1e-6f));
    CHECK(m[4]->skin == 0.f);
    CHECK(m[4]->skinScatter == 1.f);
    CHECK(m[5]->skin == 1.f);
    CHECK(m[5]->hair == 1.f);
    auto copy = m[1]->clone();
    REQUIRE(copy->as<MeshStandardMaterial>());
    CHECK(copy->as<MeshStandardMaterial>()->skin == 0.5f);
    CHECK(copy->as<MeshStandardMaterial>()->skinScatter == 2.f);
}

// Indices in a document are its word only: one outside its array (or negative)
// must neither grow that array nor read past it. A bad mesh, material, texture,
// image, skin or light reference is skipped with a warning; an accessor the
// load cannot do without, or too few numbers where a fixed count is read, fails
// the load or drops that property instead of reading out of bounds.
TEST_CASE("GLTFLoader does not trust document indices") {
    TriangleDoc doc({0, 1, 2});
    GLTFLoader loader;
    const auto withNodes = [](std::string json, const std::string& nodes) {
        const std::string from = R"("nodes":[{"mesh":0}])";
        json.replace(json.find(from), from.size(), nodes);
        return json;
    };
    const auto load = [&](const std::string& json) { return loader.load(makeGlb(json, doc.bin.data)); };

    for (const std::string idx : {"-1", "7"}) {
        DYNAMIC_SECTION("mesh " << idx) {
            LogCapture log;
            auto res = load(withNodes(doc.json(doc.goodPosView()), R"("nodes":[{"mesh":)" + idx + "}]"));
            REQUIRE(res);
            CHECK(firstMesh(res->scene.get()) == nullptr);
            CHECK(log.mentions("Mesh " + idx));
        }
        DYNAMIC_SECTION("material " << idx) {
            LogCapture log;
            auto res = load(doc.json(doc.goodPosView(), R"("materials":[{"name":"m"}],)", R"(,"material":)" + idx));
            REQUIRE(res);
            auto* mesh = firstMesh(res->scene.get());
            REQUIRE(mesh);
            auto* material = mesh->material()->as<MeshStandardMaterial>();
            REQUIRE(material);
            CHECK(material->name.empty());// the default material, not material 0
            CHECK(log.mentions("Material " + idx));
        }
        DYNAMIC_SECTION("texture " << idx) {
            LogCapture log;
            auto res = load(doc.json(doc.goodPosView(),
                                     R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":)" + idx + "}}}],",
                                     R"(,"material":0)"));
            REQUIRE(res);
            auto* mesh = firstMesh(res->scene.get());
            REQUIRE(mesh);
            CHECK(mesh->material()->as<MeshStandardMaterial>()->map == nullptr);
            CHECK(log.mentions("Texture " + idx));
        }
        DYNAMIC_SECTION("accessor " << idx << " of an instancing attribute") {
            auto res = load(withNodes(doc.json(doc.goodPosView()),
                                      R"("nodes":[{"mesh":0,"extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"TRANSLATION":)" +
                                              idx + "}}}}]"));
            CHECK_FALSE(res.has_value());
        }
        DYNAMIC_SECTION("light " << idx) {
            LogCapture log;
            auto res = load(withNodes(doc.json(doc.goodPosView(), R"("extensions":{"KHR_lights_punctual":{"lights":[{"type":"point"}]}},)"),
                                      R"("nodes":[{"mesh":0,"extensions":{"KHR_lights_punctual":{"light":)" + idx + "}}}]"));
            REQUIRE(res);
            int lights = 0;
            res->scene->traverseType<Light>([&](Light&) { ++lights; });
            CHECK(lights == 0);
            CHECK(log.mentions("light " + idx));
        }
    }

    SECTION("image past the end") {
        LogCapture log;
        auto res = load(doc.json(doc.goodPosView(),
                                 R"("textures":[{"source":7}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],)",
                                 R"(,"material":0)"));
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        CHECK(mesh->material()->as<MeshStandardMaterial>()->map == nullptr);
        CHECK(log.mentions("Image 7"));
    }

    SECTION("skin past the end") {
        LogCapture log;
        auto res = load(withNodes(doc.json(doc.goodPosView(), R"("skins":[{"joints":[1]}],)"),
                                  R"("nodes":[{"mesh":0,"skin":5},{"name":"bone"}])"));
        REQUIRE(res);
        CHECK(firstMesh(res->scene.get()));
        CHECK(log.mentions("skin 5"));
    }

    SECTION("a skin with fewer inverse bind matrices than joints") {
        // accessor 0 holds 9 floats, not the 16 one joint needs
        auto res = load(withNodes(doc.json(doc.goodPosView(), R"("skins":[{"joints":[1],"inverseBindMatrices":0}],)"),
                                  R"("nodes":[{"mesh":0,"skin":0},{"name":"bone"}])"));
        CHECK_FALSE(res.has_value());
    }

    SECTION("a node translation with too few numbers") {
        LogCapture log;
        auto res = load(withNodes(doc.json(doc.goodPosView()), R"("nodes":[{"mesh":0,"translation":[5]}])"));
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        CHECK(mesh->position.x == 0.f);
        CHECK(log.mentions("translation"));
    }

    SECTION("the well-formed document still loads") {
        auto res = load(doc.json(doc.goodPosView()));
        REQUIRE(res);
        CHECK(firstMesh(res->scene.get()));
    }
}

TEST_CASE("GLTFLoader does not read past a missing key or a short array") {
    TriangleDoc doc({0, 1, 2});
    GLTFLoader loader;
    const auto replace = [](std::string json, const std::string& from, const std::string& to) {
        json.replace(json.find(from), from.size(), to);
        return json;
    };
    const auto load = [&](const std::string& json) { return loader.load(makeGlb(json, doc.bin.data)); };
    const auto withMaterial = [&](const std::string& materials) {
        return load(doc.json(doc.goodPosView(), R"("materials":)" + materials + ",", R"(,"material":0)"));
    };

    SECTION("a mesh without primitives") {
        LogCapture log;
        auto res = load(replace(doc.json(doc.goodPosView()),
                                R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}])",
                                R"("meshes":[{"name":"empty"}])"));
        REQUIRE(res);
        CHECK(firstMesh(res->scene.get()) == nullptr);
        CHECK(log.mentions("primitives"));
    }

    for (const std::string sampler : {R"({"output":0})", R"({"input":0})"}) {
        DYNAMIC_SECTION("an animation sampler " << sampler) {
            LogCapture log;
            auto res = load(doc.json(doc.goodPosView(),
                                     R"("animations":[{"channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],"samplers":[)" +
                                             sampler + "]}],"));
            REQUIRE(res);
            CHECK(res->animations.empty());
            CHECK(log.mentions("Sampler 0 of animation 0"));
        }
    }

    SECTION("a node light without an index") {
        LogCapture log;
        auto res = load(replace(doc.json(doc.goodPosView(), R"("extensions":{"KHR_lights_punctual":{"lights":[{"type":"point"}]}},)"),
                                R"("nodes":[{"mesh":0}])", R"("nodes":[{"mesh":0,"extensions":{"KHR_lights_punctual":{}}}])"));
        REQUIRE(res);
        int lights = 0;
        res->scene->traverseType<Light>([&](Light&) { ++lights; });
        CHECK(lights == 0);
        CHECK(log.mentions("light"));
    }

    SECTION("a baseColorFactor of one number") {
        LogCapture log;
        auto res = withMaterial(R"([{"pbrMetallicRoughness":{"baseColorFactor":[0.5]}}])");
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        auto* material = mesh->material()->as<MeshStandardMaterial>();
        REQUIRE(material);
        CHECK(material->color.r == 1.f);
        CHECK(log.mentions("baseColorFactor"));
    }

    SECTION("an unlit material's baseColorFactor of two numbers") {
        LogCapture log;
        auto res = withMaterial(R"([{"pbrMetallicRoughness":{"baseColorFactor":[0.5,0.5]},"extensions":{"KHR_materials_unlit":{}}}])");
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        auto* material = mesh->material()->as<MeshBasicMaterial>();
        REQUIRE(material);
        CHECK(material->color.r == 1.f);
        CHECK(log.mentions("baseColorFactor"));
    }

    SECTION("an emissiveFactor of one number") {
        LogCapture log;
        auto res = withMaterial(R"([{"emissiveFactor":[1]}])");
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        auto* material = mesh->material()->as<MeshStandardMaterial>();
        REQUIRE(material);
        CHECK(material->emissive.r == 0.f);
        CHECK(log.mentions("emissiveFactor"));
    }

    SECTION("a texture transform whose offset and scale have one number") {
        Bin bin;
        const size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
        const size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
        const size_t idxOff = bin.put<uint16_t>({0, 1, 2});
        const size_t pngOff = bin.putBytes(kPng2x2);
        const std::string json = R"({
          "asset":{"version":"2.0"},
          "buffers":[{"byteLength":)" + std::to_string(bin.data.size()) + R"(}],
          "bufferViews":[
            {"buffer":0,"byteOffset":)" + std::to_string(posOff) + R"(,"byteLength":36},
            {"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":24},
            {"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},
            {"buffer":0,"byteOffset":)" + std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(}],
          "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
            {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
          "images":[{"bufferView":3,"mimeType":"image/png"}],
          "textures":[{"source":0}],
          "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,
            "extensions":{"KHR_texture_transform":{"offset":[0.5],"scale":[2]}}}}}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
          "nodes":[{"mesh":0}],
          "scenes":[{"nodes":[0]}]
        })";

        LogCapture log;
        auto res = loader.load(makeGlb(json, bin.data));
        REQUIRE(res);
        auto* mesh = firstMesh(res->scene.get());
        REQUIRE(mesh);
        auto* material = mesh->material()->as<MeshStandardMaterial>();
        REQUIRE(material);
        REQUIRE(material->map);
        CHECK(material->map->offset.x == 0.f);
        CHECK(material->map->repeat.x == 1.f);
        CHECK(log.mentions("offset"));
        CHECK(log.mentions("scale"));
    }
}

// With two images or more they are decoded ahead, on the thread pool, and handed out as the materials ask. Each
// texture has to come out as it would alone: its own image's pixels, its sampler and colour space, and the failures
// reported as before.
TEST_CASE("GLTFLoader gives each of several images to the textures that name it") {
    Bin bin;
    size_t posOff = bin.put<float>({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f});
    size_t uvOff = bin.put<float>({0.f, 0.f, 1.f, 0.f, 0.f, 1.f});
    size_t idxOff = bin.put<uint16_t>({0, 1, 2});
    size_t pngOff = bin.putBytes(kPng2x2);
    size_t webpOff = bin.putBytes(kWebp2x2);

    const auto document = [&](const std::string& webpLength) {
        return R"({
          "asset":{"version":"2.0"},
          "buffers":[{"byteLength":)" +
               std::to_string(bin.data.size()) + R"(}],
          "bufferViews":[
            {"buffer":0,"byteOffset":)" +
               std::to_string(posOff) + R"(,"byteLength":36},
            {"buffer":0,"byteOffset":)" +
               std::to_string(uvOff) + R"(,"byteLength":24},
            {"buffer":0,"byteOffset":)" +
               std::to_string(idxOff) + R"(,"byteLength":6},
            {"buffer":0,"byteOffset":)" +
               std::to_string(pngOff) + R"(,"byteLength":)" + std::to_string(kPng2x2.size()) + R"(},
            {"buffer":0,"byteOffset":)" +
               std::to_string(webpOff) + R"(,"byteLength":)" + webpLength + R"(}],
          "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
            {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
          "images":[
            {"bufferView":3,"mimeType":"image/png"},
            {"bufferView":4,"mimeType":"image/webp"},
            {"uri":"data:image/webp;base64,)" +
               utils::base64Encode(kWebp2x2) + R"("},
            {"uri":"threepp_gltf_no_such_image.png"}],
          "samplers":[{"magFilter":9728},{"wrapS":33071,"wrapT":33071}],
          "textures":[{"source":0,"sampler":0},{"source":1},{"source":0,"sampler":1},{"source":2},{"source":3}],
          "materials":[
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"normalTexture":{"index":2}},
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":1}}},
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":3}}},
            {"pbrMetallicRoughness":{"baseColorTexture":{"index":4}}}],
          "meshes":[
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]},
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":1}]},
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":2}]},
            {"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":3}]}],
          "nodes":[{"mesh":0},{"mesh":1},{"mesh":2},{"mesh":3}],
          "scenes":[{"nodes":[0,1,2,3]}]
        })";
    };

    GLTFLoader loader;

    SECTION("pixels, sampler, colour space and retained bytes") {
        LogCapture log;
        auto res = loader.load(makeGlb(document(std::to_string(kWebp2x2.size())), bin.data), fs::temp_directory_path());
        REQUIRE(res);
        std::vector<Mesh*> meshes;
        collectMeshes(res->scene.get(), meshes);
        REQUIRE(meshes.size() == 4);
        std::vector<MeshStandardMaterial*> mats;
        for (auto* mesh : meshes) mats.push_back(mesh->material()->as<MeshStandardMaterial>());

        const auto png = ImageLoader().load(kPng2x2, 4, false);
        const auto webp = ImageLoader().load(kWebp2x2, 4, false);
        REQUIRE(png);
        REQUIRE(webp);
        REQUIRE(png->data<unsigned char>() != webp->data<unsigned char>());

        // one image, two textures: the same pixels, each with its own sampler and colour space
        const auto& map = mats[0]->map;
        const auto& normal = mats[0]->normalMap;
        REQUIRE(map);
        REQUIRE(normal);
        CHECK(map != normal);
        CHECK(map->image().data<unsigned char>() == png->data<unsigned char>());
        CHECK(normal->image().data<unsigned char>() == png->data<unsigned char>());
        CHECK(map->colorSpace == ColorSpace::sRGB);
        CHECK(normal->colorSpace == ColorSpace::Linear);
        CHECK(map->magFilter == Filter::Nearest);
        CHECK(normal->magFilter == Filter::Linear);
        CHECK(map->wrapS == TextureWrapping::Repeat);
        CHECK(normal->wrapS == TextureWrapping::ClampToEdge);
        REQUIRE_FALSE(map->encodedSource.empty());
        REQUIRE_FALSE(normal->encodedSource.empty());
        CHECK(*map->encodedSource.bytes == kPng2x2);
        CHECK(*normal->encodedSource.bytes == kPng2x2);

        REQUIRE(mats[1]->map);
        CHECK(mats[1]->map->image().data<unsigned char>() == webp->data<unsigned char>());
        REQUIRE(mats[2]->map);// the data: URI
        CHECK(mats[2]->map->image().data<unsigned char>() == webp->data<unsigned char>());

        // the missing file costs its texture only, and is said once
        CHECK(mats[3]->map == nullptr);
        int said = 0;
        for (const auto& message : log.messages) said += message.find("threepp_gltf_no_such_image.png") != std::string::npos;
        CHECK(said == 1);
    }

    SECTION("an image view past the buffer still fails the load") {
        std::optional<GLTFResult> res;
        REQUIRE_NOTHROW(res = loader.load(makeGlb(document("100000000"), bin.data), fs::temp_directory_path()));
        CHECK_FALSE(res.has_value());
    }
}
