#include <catch2/catch_test_macros.hpp>

#include "threepp/loaders/MTLLoader.hpp"
#include "threepp/loaders/OBJLoader.hpp"
#include "threepp/materials/MeshPhongMaterial.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"

#include "tiny_png.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    std::filesystem::path writeTempFile(const std::string& name, const std::string& contents) {
        auto path = std::filesystem::temp_directory_path() / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << contents;
        out.close();
        return path;
    }

    int positionCount(const std::shared_ptr<Group>& group) {
        REQUIRE(group);
        REQUIRE(group->children.size() == 1);
        auto mesh = group->children.front()->as<Mesh>();
        REQUIRE(mesh);
        auto geometry = mesh->geometry();
        REQUIRE(geometry);
        auto* position = geometry->getAttribute<float>("position");
        REQUIRE(position);
        return position->count();
    }

    // Load a snippet, returning the produced group. A file whose every face was
    // dropped yields a group with no children (the loader skips empty geometry).
    std::shared_ptr<Group> loadObj(const std::string& name, const std::string& contents) {
        auto path = writeTempFile(name, contents);
        OBJLoader loader;
        loader.useCache = false;
        auto group = loader.load(path, false);
        std::filesystem::remove(path);
        return group;
    }

}// namespace

TEST_CASE("OBJLoader handles vertex-only faces without crashing") {

    // `f 1 2 3` has no slashes, so each face-vertex token has no uv/normal
    // component. This previously read out of bounds and crashed.
    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "f 1 2 3\n";

    auto path = writeTempFile("threepp_vertex_only.obj", obj);

    OBJLoader loader;
    loader.useCache = false;
    auto group = loader.load(path, false);

    // One triangle -> three position vertices.
    CHECK(positionCount(group) == 3);

    std::filesystem::remove(path);
}

TEST_CASE("OBJLoader handles vertex-only quads (triangulated)") {

    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 1.0 1.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "f 1 2 3 4\n";

    auto path = writeTempFile("threepp_vertex_only_quad.obj", obj);

    OBJLoader loader;
    loader.useCache = false;
    auto group = loader.load(path, false);

    // A quad triangulates into two triangles -> six position vertices.
    CHECK(positionCount(group) == 6);

    std::filesystem::remove(path);
}

TEST_CASE("OBJLoader handles all face-vertex token forms") {

    // Exercise `v`, `v/vt`, `v//vn` and `v/vt/vn` in a single file. None should
    // index out of bounds regardless of which components are present.
    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "vt 0.0 0.0\n"
            "vt 1.0 0.0\n"
            "vt 0.0 1.0\n"
            "vn 0.0 0.0 1.0\n";

    SECTION("v/vt") {
        auto path = writeTempFile("threepp_v_vt.obj", obj + "f 1/1 2/2 3/3\n");
        OBJLoader loader;
        loader.useCache = false;
        auto group = loader.load(path, false);
        CHECK(positionCount(group) == 3);
        std::filesystem::remove(path);
    }

    SECTION("v//vn") {
        auto path = writeTempFile("threepp_v_vn.obj", obj + "f 1//1 2//1 3//1\n");
        OBJLoader loader;
        loader.useCache = false;
        auto group = loader.load(path, false);
        CHECK(positionCount(group) == 3);
        std::filesystem::remove(path);
    }

    SECTION("v/vt/vn") {
        auto path = writeTempFile("threepp_v_vt_vn.obj", obj + "f 1/1/1 2/2/1 3/3/1\n");
        OBJLoader loader;
        loader.useCache = false;
        auto group = loader.load(path, false);
        CHECK(positionCount(group) == 3);
        std::filesystem::remove(path);
    }
}

// Face indices come straight out of the file and were fed to operator[] with no
// range check, so a truncated or hand-edited .obj could read far past the end of
// the vertex array. Every case below is a heap out-of-bounds read before the
// fix; after it, the offending face is dropped and the rest of the file loads.
TEST_CASE("OBJLoader rejects out-of-range face indices") {

    const std::string threeVerts =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 0.0 1.0 0.0\n";

    SECTION("index far past the end") {
        auto group = loadObj("threepp_oob_high.obj", threeVerts + "f 1 2 999999\n");
        REQUIRE(group);
        CHECK(group->children.empty());// the only face was dropped
    }

    SECTION("index one past the end") {
        auto group = loadObj("threepp_oob_off_by_one.obj", threeVerts + "f 1 2 4\n");
        REQUIRE(group);
        CHECK(group->children.empty());
    }

    SECTION("index 0 is never valid in OBJ") {
        // The old arithmetic mapped 0 to exactly one-past-the-end.
        auto group = loadObj("threepp_oob_zero.obj", threeVerts + "f 0 1 2\n");
        REQUIRE(group);
        CHECK(group->children.empty());
    }

    SECTION("negative index below the start") {
        auto group = loadObj("threepp_oob_neg.obj", threeVerts + "f -1 -2 -99\n");
        REQUIRE(group);
        CHECK(group->children.empty());
    }

    SECTION("a bad face does not discard the good ones") {
        auto group = loadObj("threepp_oob_mixed.obj",
                             threeVerts + "f 1 2 3\n"
                                          "f 1 2 999999\n"
                                          "f 3 2 1\n");
        // Two surviving triangles -> six vertices.
        CHECK(positionCount(group) == 6);
    }

    SECTION("out-of-range uv drops the whole face, keeping buffers in step") {
        // Emitting the position and then bailing on the uv would leave
        // position/uv permanently misaligned for the rest of the file.
        auto group = loadObj("threepp_oob_uv.obj",
                             threeVerts +
                                     "vt 0.0 0.0\n"
                                     "f 1/1 2/1 3/9\n"
                                     "f 1/1 2/1 3/1\n");
        REQUIRE(group);
        REQUIRE(group->children.size() == 1);
        auto* mesh = group->children.front()->as<Mesh>();
        REQUIRE(mesh);
        auto geometry = mesh->geometry();
        REQUIRE(geometry);
        auto* position = geometry->getAttribute<float>("position");
        auto* uv = geometry->getAttribute<float>("uv");
        REQUIRE(position);
        REQUIRE(uv);
        CHECK(position->count() == 3);// only the second face survived
        CHECK(uv->count() == position->count());
    }
}

TEST_CASE("OBJLoader resolves negative face indices relative to the end") {

    // -1 is the last vertex declared so far, so `f -3 -2 -1` is `f 1 2 3`.
    auto relative = loadObj("threepp_neg_rel.obj",
                            "v 0.0 0.0 0.0\n"
                            "v 1.0 0.0 0.0\n"
                            "v 0.0 1.0 0.0\n"
                            "f -3 -2 -1\n");
    auto absolute = loadObj("threepp_neg_abs.obj",
                            "v 0.0 0.0 0.0\n"
                            "v 1.0 0.0 0.0\n"
                            "v 0.0 1.0 0.0\n"
                            "f 1 2 3\n");

    REQUIRE(positionCount(relative) == 3);
    REQUIRE(positionCount(absolute) == 3);

    auto posOf = [](const std::shared_ptr<Group>& g) {
        return g->children.front()->as<Mesh>()->geometry()->getAttribute<float>("position")->array();
    };
    CHECK(posOf(relative) == posOf(absolute));
}

TEST_CASE("OBJLoader turns l records into line segments") {

    // A four-vertex polyline is three segments; LineSegments wants both
    // endpoints of each, so six positions. `l` records used to be skipped.
    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 1.0 1.0 0.0\n"
            "v 0.0 1.0 0.0\n"
            "l 1 2 3 4\n";

    auto group = loadObj("threepp_obj_lines.obj", obj);
    REQUIRE(group);
    REQUIRE(group->children.size() == 1);
    auto* lines = group->children.front()->as<LineSegments>();
    REQUIRE(lines);
    auto* position = lines->geometry()->getAttribute<float>("position");
    REQUIRE(position);
    REQUIRE(position->count() == 6);
    // segment 0: v1 -> v2, segment 1: v2 -> v3, segment 2: v3 -> v4
    CHECK(position->getX(1) == 1.f);
    CHECK(position->getX(2) == 1.f);
    CHECK(position->getY(3) == 1.f);
    CHECK(position->getX(5) == 0.f);
    CHECK(position->getY(5) == 1.f);
    CHECK(lines->geometry()->getAttribute<float>("uv") == nullptr);
}

TEST_CASE("OBJLoader keeps the texture coordinates of an l record") {

    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "v 1.0 1.0 0.0\n"
            "vt 0.0 0.0\n"
            "vt 0.5 0.0\n"
            "vt 1.0 0.0\n"
            "l 1/1 2/2 3/3\n";

    auto group = loadObj("threepp_obj_lines_uv.obj", obj);
    REQUIRE(group);
    REQUIRE(group->children.size() == 1);
    auto* lines = group->children.front()->as<LineSegments>();
    REQUIRE(lines);
    auto* uv = lines->geometry()->getAttribute<float>("uv");
    REQUIRE(uv);
    REQUIRE(uv->count() == 4);
    CHECK(uv->getX(1) == 0.5f);
    CHECK(uv->getX(2) == 0.5f);
    CHECK(uv->getX(3) == 1.f);
}

TEST_CASE("OBJLoader drops an l record with an out-of-range index") {

    const std::string obj =
            "v 0.0 0.0 0.0\n"
            "v 1.0 0.0 0.0\n"
            "l 1 2 9\n";

    auto group = loadObj("threepp_obj_lines_bad.obj", obj);
    REQUIRE(group);
    // The whole record is dropped, and an object with no geometry is skipped.
    CHECK(group->children.empty());
}

TEST_CASE("OBJLoader reads vertex colours from v x y z r g b") {

    // Tabs and repeated spaces separate fields as well as single spaces.
    const std::string obj =
            "v 0 0 0 1 0 0\n"
            "v\t1 0 0  0 1 0\n"
            "v 0 1 0 0 0 1\n"
            "f 1 2 3\n";

    auto group = loadObj("threepp_obj_colors.obj", obj);
    REQUIRE(positionCount(group) == 3);
    auto mesh = group->children.front()->as<Mesh>();
    auto* color = mesh->geometry()->getAttribute<float>("color");
    REQUIRE(color);
    REQUIRE(color->count() == 3);
    CHECK(color->getX(0) == 1.f);
    CHECK(color->getY(1) == 1.f);
    CHECK(color->getZ(2) == 1.f);
    CHECK(color->getY(0) == 0.f);
    CHECK(mesh->material()->vertexColors);
}

TEST_CASE("OBJLoader keeps colours aligned when only some vertices have one") {

    // Vertex 1 has no colour, vertex 2 does: vertex 1 reads white and
    // vertex 3 picks up its own colour, not vertex 2's.
    const std::string obj =
            "v 0 0 0\n"
            "v 1 0 0 0 1 0\n"
            "v 0 1 0 0 0 1\n"
            "f 1 2 3\n";

    auto group = loadObj("threepp_obj_colors_partial.obj", obj);
    REQUIRE(positionCount(group) == 3);
    auto mesh = group->children.front()->as<Mesh>();
    auto* color = mesh->geometry()->getAttribute<float>("color");
    REQUIRE(color);
    REQUIRE(color->count() == 3);
    CHECK(color->getX(0) == 1.f);
    CHECK(color->getY(0) == 1.f);
    CHECK(color->getZ(0) == 1.f);
    CHECK(color->getX(1) == 0.f);
    CHECK(color->getY(1) == 1.f);
    CHECK(color->getZ(2) == 1.f);
    CHECK(color->getY(2) == 0.f);
}

TEST_CASE("OBJLoader drops an object's colours when they begin part way through it") {

    // The first face is emitted before any vertex has a colour, the second
    // after: a color attribute for only the second would be shorter than
    // position, so the object loads without one.
    const std::string obj =
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "f 1 2 3\n"
            "v 1 1 0 1 0 0\n"
            "f 2 4 3\n";

    auto group = loadObj("threepp_obj_colors_late.obj", obj);
    REQUIRE(positionCount(group) == 6);
    auto mesh = group->children.front()->as<Mesh>();
    CHECK(mesh->geometry()->getAttribute<float>("color") == nullptr);
    CHECK_FALSE(mesh->material()->vertexColors);
}

TEST_CASE("OBJLoader reads a short v line as zeros instead of past its fields") {

    const std::string obj =
            "v 1\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "vt 0.5\n"
            "vt 1 0\n"
            "vt 0 1\n"
            "f 1/1 2/2 3/3\n";

    auto group = loadObj("threepp_obj_short_v.obj", obj);
    REQUIRE(positionCount(group) == 3);
    auto mesh = group->children.front()->as<Mesh>();
    auto* position = mesh->geometry()->getAttribute<float>("position");
    CHECK(position->getX(0) == 1.f);
    CHECK(position->getY(0) == 0.f);
    CHECK(position->getZ(0) == 0.f);
    auto* uv = mesh->geometry()->getAttribute<float>("uv");
    REQUIRE(uv);
    CHECK(uv->getX(0) == 0.5f);
    CHECK(uv->getY(0) == 0.f);
    CHECK(mesh->geometry()->getAttribute<float>("color") == nullptr);
    CHECK_FALSE(mesh->material()->vertexColors);
}

TEST_CASE("MTLLoader leaves a map empty when its file is missing") {

    // map_Kd names a file that is not there: TextureLoader returns null, and
    // the material used to dereference it.
    const std::string mtl =
            "newmtl red\n"
            "Kd 1.0 0.0 0.0\n"
            "map_Kd threepp_no_such_texture.png\n"
            "map_Bump threepp_no_such_normal.png\n";

    auto path = writeTempFile("threepp_missing_map.mtl", mtl);

    MTLLoader loader;
    auto creator = loader.load(path);
    std::filesystem::remove(path);
    REQUIRE(creator);

    auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("red"));
    REQUIRE(material);
    CHECK(material->map == nullptr);
    CHECK(material->bumpMap == nullptr);
    CHECK(material->color.r == 1.0f);
    CHECK(material->color.g == 0.0f);
}

TEST_CASE("OBJLoader does not carry one file's .mtl into the next load") {

    // ModelLoader keeps one OBJLoader per thread. The first file's .mtl used to
    // stay on the loader, so a second file without an .mtl took its materials.
    const auto temp = std::filesystem::temp_directory_path();
    const auto firstObj = writeTempFile("threepp_mtl_reuse_first.obj",
                                        "mtllib threepp_mtl_reuse_first.mtl\n"
                                        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                        "usemtl red\n"
                                        "f 1 2 3\n");
    const auto firstMtl = writeTempFile("threepp_mtl_reuse_first.mtl", "newmtl red\nKd 1 0 0\n");
    const auto secondObj = writeTempFile("threepp_mtl_reuse_second.obj",
                                         "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                         "usemtl red\n"
                                         "f 1 2 3\n");
    std::filesystem::remove(temp / "threepp_mtl_reuse_second.mtl");

    OBJLoader loader;
    loader.useCache = false;

    auto first = loader.load(firstObj);
    REQUIRE(first);
    REQUIRE(first->children.size() == 1);
    auto red = std::dynamic_pointer_cast<MeshPhongMaterial>(first->children.front()->as<Mesh>()->material());
    REQUIRE(red);
    CHECK(red->name == "red");
    CHECK(red->color.g == 0.0f);

    auto second = loader.load(secondObj);
    REQUIRE(second);
    REQUIRE(second->children.size() == 1);
    auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(second->children.front()->as<Mesh>()->material());
    REQUIRE(material);
    CHECK(material != red);
    CHECK(material->name == "red");
    CHECK(material->color.g == 1.0f);// the default white, not the first file's red

    std::filesystem::remove(firstObj);
    std::filesystem::remove(firstMtl);
    std::filesystem::remove(secondObj);
}

TEST_CASE("OBJLoader loads the material libraries a file names") {

    // Only <stem>.mtl was tried, whatever the file's mtllib lines said. A
    // material comes from the library named last before its usemtl.
    const auto temp = std::filesystem::temp_directory_path();
    std::filesystem::remove(temp / "threepp_obj_mtllib.mtl");
    const auto obj = writeTempFile("threepp_obj_mtllib.obj",
                                   "mtllib threepp_obj_mtllib_reds.mtl\n"
                                   "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                                   "usemtl red\n"
                                   "f 1 2 3\n"
                                   "mtllib threepp_obj_mtllib_blues.mtl\n"
                                   "usemtl blue\n"
                                   "f 2 4 3\n");
    const auto reds = writeTempFile("threepp_obj_mtllib_reds.mtl", "newmtl red\nKd 1 0 0\n");
    const auto blues = writeTempFile("threepp_obj_mtllib_blues.mtl", "newmtl blue\nKd 0 0 1\n");

    OBJLoader loader;
    loader.useCache = false;
    auto group = loader.load(obj);
    REQUIRE(group);
    REQUIRE(group->children.size() == 1);
    const auto& materials = group->children.front()->as<Mesh>()->materials();
    REQUIRE(materials.size() == 2);

    auto red = std::dynamic_pointer_cast<MeshPhongMaterial>(materials[0]);
    REQUIRE(red);
    CHECK(red->name == "red");
    CHECK(red->color.r == 1.0f);
    CHECK(red->color.g == 0.0f);

    auto blue = std::dynamic_pointer_cast<MeshPhongMaterial>(materials[1]);
    REQUIRE(blue);
    CHECK(blue->name == "blue");
    CHECK(blue->color.r == 0.0f);
    CHECK(blue->color.b == 1.0f);

    std::filesystem::remove(obj);
    std::filesystem::remove(reds);
    std::filesystem::remove(blues);
}

TEST_CASE("OBJLoader uses the materials given with setMaterials when it does not look for an .mtl") {

    const auto mtl = writeTempFile("threepp_obj_given_materials_lib.mtl", "newmtl red\nKd 1 0 0\n");
    const auto obj = writeTempFile("threepp_obj_given_materials.obj",
                                   "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                   "usemtl red\n"
                                   "f 1 2 3\n");

    OBJLoader loader;
    loader.useCache = false;
    loader.setMaterials(MTLLoader().load(mtl));

    auto group = loader.load(obj, false);
    REQUIRE(group);
    REQUIRE(group->children.size() == 1);
    auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(group->children.front()->as<Mesh>()->material());
    REQUIRE(material);
    CHECK(material->name == "red");
    CHECK(material->color.r == 1.0f);
    CHECK(material->color.g == 0.0f);

    std::filesystem::remove(obj);
    std::filesystem::remove(mtl);
}

TEST_CASE("OBJLoader does not change a material it shares with other meshes") {

    // A MaterialCreator hands every mesh that names a material the same
    // instance, so one mesh's flat shading and vertex colours must not be
    // written onto it: the meshes loaded before would take them too.
    const auto temp = std::filesystem::temp_directory_path();
    const auto mtl = writeTempFile("threepp_obj_shared_material_lib.mtl", "newmtl shared\nKd 0 1 0\n");
    const auto flatObj = writeTempFile("threepp_obj_shared_flat.obj",
                                       "v 0 0 0 1 0 0\nv 1 0 0 1 0 0\nv 0 1 0 1 0 0\n"
                                       "usemtl shared\n"
                                       "s off\n"
                                       "f 1 2 3\n");
    const auto smoothObj = writeTempFile("threepp_obj_shared_smooth.obj",
                                         "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                         "usemtl shared\n"
                                         "s 1\n"
                                         "f 1 2 3\n");
    std::filesystem::remove(temp / "threepp_obj_shared_flat.mtl");
    std::filesystem::remove(temp / "threepp_obj_shared_smooth.mtl");

    auto creator = MTLLoader().load(mtl);
    creator->preload();

    OBJLoader loader;
    loader.useCache = false;
    loader.setMaterials(creator);

    auto flat = loader.load(flatObj);
    auto smooth = loader.load(smoothObj);
    REQUIRE(flat);
    REQUIRE(smooth);
    REQUIRE(flat->children.size() == 1);
    REQUIRE(smooth->children.size() == 1);

    auto flatMaterial = std::dynamic_pointer_cast<MeshPhongMaterial>(flat->children.front()->as<Mesh>()->material());
    auto smoothMaterial = std::dynamic_pointer_cast<MeshPhongMaterial>(smooth->children.front()->as<Mesh>()->material());
    REQUIRE(flatMaterial);
    REQUIRE(smoothMaterial);

    CHECK(flatMaterial->flatShading);
    CHECK(flatMaterial->vertexColors);
    CHECK(flatMaterial->color.g == 1.0f);
    CHECK_FALSE(smoothMaterial->flatShading);
    CHECK_FALSE(smoothMaterial->vertexColors);
    CHECK(smoothMaterial->color.g == 1.0f);

    // The creator's own material is still as the .mtl made it.
    auto own = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("shared"));
    REQUIRE(own);
    CHECK_FALSE(own->flatShading);
    CHECK_FALSE(own->vertexColors);

    std::filesystem::remove(flatObj);
    std::filesystem::remove(smoothObj);
    std::filesystem::remove(mtl);
}

TEST_CASE("MTLLoader gives a material name its file does not define a default material") {

    // MaterialCreator looked the name up with .at() and threw; three.js makes a
    // default material. An .obj names "" for faces before any usemtl.
    const auto mtl = writeTempFile("threepp_mtl_undefined.mtl", "newmtl red\nKd 1 0 0\n");

    SECTION("through MaterialCreator") {
        auto creator = MTLLoader().load(mtl);
        REQUIRE(creator);

        std::shared_ptr<Material> material;
        REQUIRE_NOTHROW(material = creator->create("not_in_the_file"));
        REQUIRE(material);
        CHECK(material->name == "not_in_the_file");
        CHECK_NOTHROW(creator->create(""));
    }

    SECTION("through OBJLoader, for faces before any usemtl") {
        const auto obj = writeTempFile("threepp_mtl_undefined.obj",
                                       "mtllib threepp_mtl_undefined.mtl\n"
                                       "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                                       "f 1 2 3\n");
        OBJLoader loader;
        loader.useCache = false;
        std::shared_ptr<Group> group;
        REQUIRE_NOTHROW(group = loader.load(obj));
        CHECK(positionCount(group) == 3);
        std::filesystem::remove(obj);
    }

    std::filesystem::remove(mtl);
}

TEST_CASE("MTLLoader's material options convert the colours as three.js does") {

    // convert() restarted its loop at the first property that was not Kd, Ka or
    // Ks (every material has a name), so any options hung the load.
    const auto mtl = writeTempFile("threepp_mtl_options.mtl",
                                   "newmtl orange\nKd 255 128 0\nKs 0 0 0\nNs 10\n");

    MTLLoader loader;
    MaterialOptions options;
    options.normalizeRGB = true;
    options.ignoreZeroRGBs = true;
    options.side = Side::Double;
    loader.materialOptions = options;
    auto creator = loader.load(mtl);
    REQUIRE(creator);

    auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("orange"));
    REQUIRE(material);
    CHECK(material->color.r == 1.f);
    CHECK(material->color.g == 128.f / 255.f);
    CHECK(material->color.b == 0.f);
    // Ks 0 0 0 was left out, so the default specular stays.
    CHECK(material->specular.getHex() == MeshPhongMaterial::create()->specular.getHex());
    CHECK(material->shininess == 10.f);
    CHECK(material->side == Side::Double);

    std::filesystem::remove(mtl);
}

TEST_CASE("MTLLoader tags colour maps sRGB and data maps linear") {

    // TextureLoader::load(path) tags NoColorSpace and the renderers decode only
    // sRGB-tagged textures, so an untagged diffuse map rendered too light.
    const auto png = loadertest::writeTinyPng("threepp_mtl_colour_space.png");
    const auto mtl = writeTempFile("threepp_mtl_colour_space.mtl",
                                   "newmtl textured\n"
                                   "map_Kd threepp_mtl_colour_space.png\n"
                                   "map_Ke threepp_mtl_colour_space.png\n"
                                   "map_Bump threepp_mtl_colour_space.png\n"
                                   "map_Ks threepp_mtl_colour_space.png\n");

    auto creator = MTLLoader().load(mtl);
    REQUIRE(creator);
    auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("textured"));
    REQUIRE(material);
    REQUIRE(material->map);
    REQUIRE(material->emissiveMap);
    REQUIRE(material->bumpMap);
    REQUIRE(material->specularMap);
    CHECK(material->map->colorSpace == ColorSpace::sRGB);
    CHECK(material->emissiveMap->colorSpace == ColorSpace::sRGB);
    CHECK(material->bumpMap->colorSpace == ColorSpace::Linear);
    CHECK(material->specularMap->colorSpace == ColorSpace::Linear);

    std::filesystem::remove(mtl);
    std::filesystem::remove(png);
}

TEST_CASE("OBJLoader reads faces whose fields are separated by tabs") {

    // `v` lines already take tabs; a face line used to be split on spaces only, so
    // `f 1<TAB>2<TAB>3` was one token and the face was dropped without a word.
    const std::string vertices =
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "v 1 1 0\n";

    SECTION("tabs between the fields") {
        auto group = loadObj("threepp_obj_tab_faces.obj", vertices + "f\t1\t2\t3\n");
        REQUIRE(group);
        CHECK(positionCount(group) == 3);
    }

    SECTION("tabs and spaces mixed, with a quad") {
        auto group = loadObj("threepp_obj_tab_space_faces.obj", vertices + "f 1 \t 3\t 4  2\n");
        REQUIRE(group);
        CHECK(positionCount(group) == 6);// two triangles
    }

    SECTION("tabs in vertex/uv/normal fields") {
        auto group = loadObj("threepp_obj_tab_vt_faces.obj",
                             vertices + "vt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n"
                                        "f\t1/1/1\t2/2/1\t3/3/1\n");
        REQUIRE(group);
        CHECK(positionCount(group) == 3);
    }
}

TEST_CASE("OBJLoader gives an object a normal for every vertex or for none of the file's") {

    // The first face names a normal and the second does not: a normal attribute
    // of three entries beside a position attribute of six reads past its buffer.
    const std::string obj =
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "v 1 1 0\n"
            "vn 0 1 0\n"
            "f 1//1 2//1 3//1\n"
            "f 1 3 4\n";

    auto group = loadObj("threepp_obj_partial_normals.obj", obj);
    REQUIRE(positionCount(group) == 6);
    auto geometry = group->children.front()->as<Mesh>()->geometry();
    auto* normal = geometry->getAttribute<float>("normal");
    REQUIRE(normal);
    CHECK(normal->count() == geometry->getAttribute<float>("position")->count());
}

TEST_CASE("OBJLoader computes normals for a file that has none") {

    // A lit mesh with no normal attribute is lit as if every normal were zero. The
    // triangle runs counter-clockwise in the xy plane, so its normal is +z.
    const std::string obj =
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "f 1 2 3\n";

    auto group = loadObj("threepp_obj_no_normals.obj", obj);
    REQUIRE(positionCount(group) == 3);
    auto* normal = group->children.front()->as<Mesh>()->geometry()->getAttribute<float>("normal");
    REQUIRE(normal);
    REQUIRE(normal->count() == 3);
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(normal->getX(i) == 0.f);
        CHECK(normal->getY(i) == 0.f);
        CHECK(normal->getZ(i) == 1.f);
    }
}

TEST_CASE("OBJLoader keeps the normals a file gives and gives lines none") {

    // The file's normal is not the face's own (+z): it is kept as written.
    auto given = loadObj("threepp_obj_given_normals.obj",
                         "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 1 0\n"
                         "f 1//1 2//1 3//1\n");
    REQUIRE(positionCount(given) == 3);
    auto* normal = given->children.front()->as<Mesh>()->geometry()->getAttribute<float>("normal");
    REQUIRE(normal);
    REQUIRE(normal->count() == 3);
    CHECK(normal->getY(0) == 1.f);
    CHECK(normal->getZ(0) == 0.f);

    // A line is not a surface, so there is nothing to compute.
    auto lines = loadObj("threepp_obj_line_normals.obj", "v 0 0 0\nv 1 0 0\nl 1 2\n");
    REQUIRE(lines);
    REQUIRE(lines->children.size() == 1);
    CHECK(lines->children.front()->as<LineSegments>()->geometry()->getAttribute<float>("normal") == nullptr);
}

TEST_CASE("MTLLoader keeps the file name after a texture's -s and -o options") {

    // `-s u v` takes two numbers, and the loader removed the option and FOUR items:
    // the file name went with them, and the material came up with no map.
    const auto png = loadertest::writeTinyPng("threepp_mtl_texture_options.png");

    const auto load = [](const std::string& mapStatement) {
        const auto mtl = writeTempFile("threepp_mtl_texture_options.mtl",
                                       "newmtl textured\n" + mapStatement + "\n");
        auto creator = MTLLoader().load(mtl);
        std::filesystem::remove(mtl);
        REQUIRE(creator);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("textured"));
        REQUIRE(material);
        return material;
    };

    SECTION("-s u v") {
        auto material = load("map_Kd -s 2 3 threepp_mtl_texture_options.png");
        REQUIRE(material->map);
        CHECK(material->map->repeat.x == 2.f);
        CHECK(material->map->repeat.y == 3.f);
    }

    SECTION("-s u v w") {
        auto material = load("map_Kd -s 2 3 1 threepp_mtl_texture_options.png");
        REQUIRE(material->map);
        CHECK(material->map->repeat.x == 2.f);
        CHECK(material->map->repeat.y == 3.f);
    }

    SECTION("-o u v and -s u v together") {
        auto material = load("map_Kd -o 0.5 0.25 -s 4 5 threepp_mtl_texture_options.png");
        REQUIRE(material->map);
        CHECK(material->map->offset.x == 0.5f);
        CHECK(material->map->offset.y == 0.25f);
        CHECK(material->map->repeat.x == 4.f);
        CHECK(material->map->repeat.y == 5.f);
    }

    std::filesystem::remove(png);
}

TEST_CASE("MTLLoader reads a texture option that is cut short without reading past it") {

    // `-s 2` has one number, and a bare `-s` or `-bm` ends the statement: the loader
    // used to read the items after them whether there were any or not.
    const auto png = loadertest::writeTinyPng("threepp_mtl_short_options.png");

    const auto load = [](const std::string& statement) {
        const auto mtl = writeTempFile("threepp_mtl_short_options.mtl", "newmtl m\n" + statement + "\n");
        auto creator = MTLLoader().load(mtl);
        std::filesystem::remove(mtl);
        REQUIRE(creator);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("m"));
        REQUIRE(material);
        return material;
    };

    SECTION("-s u keeps v at 1") {
        auto material = load("map_Kd -s 2 threepp_mtl_short_options.png");
        REQUIRE(material->map);
        CHECK(material->map->repeat.x == 2.f);
        CHECK(material->map->repeat.y == 1.f);
    }

    SECTION("-o u keeps v at 0") {
        auto material = load("map_Kd -o 0.5 threepp_mtl_short_options.png");
        REQUIRE(material->map);
        CHECK(material->map->offset.x == 0.5f);
        CHECK(material->map->offset.y == 0.f);
    }

    SECTION("-bm sets the bump scale") {
        auto material = load("map_Bump -bm 0.25 threepp_mtl_short_options.png");
        REQUIRE(material->bumpMap);
        CHECK(material->bumpScale == 0.25f);
    }

    SECTION("an option with nothing after it") {
        CHECK_NOTHROW(load("map_Kd -s"));
        CHECK_NOTHROW(load("map_Kd -o"));
        CHECK_NOTHROW(load("map_Bump -bm"));
        CHECK_NOTHROW(load("map_Kd -s 2 2"));
    }

    std::filesystem::remove(png);
}

TEST_CASE("MTLLoader ignores what comes before the first newmtl") {

    // The first key of a file that starts with a UTF-8 byte order mark is
    // "\xEF\xBB\xBFnewmtl", so the file's first material had no name and every
    // statement after it went to a material that did not exist: a null dereference.
    SECTION("a byte order mark") {
        const auto mtl = writeTempFile("threepp_mtl_bom.mtl", "\xEF\xBB\xBF" "newmtl red\nKd 1 0 0\n");
        auto creator = MTLLoader().load(mtl);
        std::filesystem::remove(mtl);
        REQUIRE(creator);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("red"));
        REQUIRE(material);
        CHECK(material->color.r == 1.f);
        CHECK(material->color.g == 0.f);
    }

    SECTION("statements before any material") {
        const auto mtl = writeTempFile("threepp_mtl_stray.mtl",
                                       "Kd 0 0 1\nmap_Kd stray.png\nNs 10\n"
                                       "newmtl green\nKd 0 1 0\n");
        std::shared_ptr<MaterialCreator> creator;
        REQUIRE_NOTHROW(creator = MTLLoader().load(mtl));
        std::filesystem::remove(mtl);
        REQUIRE(creator);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create("green"));
        REQUIRE(material);
        // the stray Kd is not the next material's
        CHECK(material->color.r == 0.f);
        CHECK(material->color.g == 1.f);
        CHECK(material->color.b == 0.f);
    }

    SECTION("through the .obj that names it") {
        // OBJLoader loads the .mtl beside the .obj by itself.
        const auto obj = writeTempFile("threepp_mtl_bom_obj.obj",
                                       "mtllib threepp_mtl_bom_obj.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl blue\nf 1 2 3\n");
        const auto mtl = writeTempFile("threepp_mtl_bom_obj.mtl",
                                       "\xEF\xBB\xBF" "Ka 0.1 0.1 0.1\nnewmtl blue\nKd 0 0 1\n");
        OBJLoader loader;
        loader.useCache = false;
        std::shared_ptr<Group> group;
        REQUIRE_NOTHROW(group = loader.load(obj));
        std::filesystem::remove(obj);
        std::filesystem::remove(mtl);
        REQUIRE(positionCount(group) == 3);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(group->children.front()->as<Mesh>()->material());
        REQUIRE(material);
        CHECK(material->name == "blue");
        CHECK(material->color.b == 1.f);
        CHECK(material->color.r == 0.f);
    }
}

TEST_CASE("MTLLoader reads a colour of one value as grey and skips one it cannot read") {

    // `Kd 0.8` is legal and means 0.8 0.8 0.8; the loader read the second and the
    // third value of a statement that has one.
    const auto mtl = writeTempFile("threepp_mtl_grey.mtl",
                                   "newmtl grey\nKd 0.5\nKs 0.25\nKe 0.125\nKa 0.75\n"
                                   "newmtl three\nKd 0.25 0.5 0.75 1\n"
                                   "newmtl two\nKd 0.25 0.5\n"
                                   "newmtl named\nKd spectral file.rfl 1.0\nKs xyz 0.1 0.2 0.3\nKe\nNs 9\n");

    std::shared_ptr<MaterialCreator> creator;
    REQUIRE_NOTHROW(creator = MTLLoader().load(mtl));
    std::filesystem::remove(mtl);
    REQUIRE(creator);

    const auto create = [&](const std::string& name) {
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(creator->create(name));
        REQUIRE(material);
        return material;
    };

    const auto grey = create("grey");
    CHECK(grey->color.r == 0.5f);
    CHECK(grey->color.g == 0.5f);
    CHECK(grey->color.b == 0.5f);
    CHECK(grey->specular.r == 0.25f);
    CHECK(grey->specular.b == 0.25f);
    CHECK(grey->emissive.g == 0.125f);

    // a fourth number is not a colour
    const auto three = create("three");
    CHECK(three->color.r == 0.25f);
    CHECK(three->color.g == 0.5f);
    CHECK(three->color.b == 0.75f);

    // two values and the spectral and xyz forms are not r g b: the default stays
    const auto defaults = MeshPhongMaterial::create();
    const auto two = create("two");
    CHECK(two->color.getHex() == defaults->color.getHex());
    const auto named = create("named");
    CHECK(named->color.getHex() == defaults->color.getHex());
    CHECK(named->specular.getHex() == defaults->specular.getHex());
    CHECK(named->shininess == 9.f);
}

TEST_CASE("OBJLoader reads an s line with no value") {

    // `result[1]` was read on the one token of a bare `s`.
    const std::string body =
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            "usemtl surface\n";

    const auto flatShading = [](const std::shared_ptr<Group>& group) {
        REQUIRE(positionCount(group) == 3);
        auto material = std::dynamic_pointer_cast<MeshPhongMaterial>(group->children.front()->as<Mesh>()->material());
        REQUIRE(material);
        return material->flatShading;
    };

    SECTION("a bare s") {
        CHECK_FALSE(flatShading(loadObj("threepp_obj_bare_s.obj", body + "s\nf 1 2 3\n")));
    }

    SECTION("a bare s turns smoothing back on") {
        CHECK_FALSE(flatShading(loadObj("threepp_obj_bare_s_on.obj", body + "s off\ns\nf 1 2 3\n")));
    }

    SECTION("s off and s 1 still say what they say") {
        CHECK(flatShading(loadObj("threepp_obj_s_off.obj", body + "s off\nf 1 2 3\n")));
        CHECK_FALSE(flatShading(loadObj("threepp_obj_s_one.obj", body + "s 1\nf 1 2 3\n")));
    }
}

TEST_CASE("OBJLoader reads a file longer than one read, with a line longer than one") {

    // The file is read in blocks: lines straddle them, the first line is longer
    // than a block, the line endings are CRLF and the last line has none.
    constexpr int triangles = 3000;
    std::string obj = "# " + std::string(200000, 'x') + "\r\n";
    for (int i = 0; i < triangles; ++i) {
        const auto x = std::to_string(i);
        obj += "v " + x + " 0 0\r\nv " + x + " 1 0\r\nv " + x + " 0 1\r\nf -3 -2 -1\r\n";
    }
    obj += "f 1 2 3";

    auto group = loadObj("threepp_obj_blocks.obj", obj);
    REQUIRE(positionCount(group) == (triangles + 1) * 3);
    auto* position = group->children.front()->as<Mesh>()->geometry()->getAttribute<float>("position");
    for (int i = 0; i < triangles; ++i) {
        REQUIRE(position->getX(i * 3) == static_cast<float>(i));
        REQUIRE(position->getY(i * 3 + 1) == 1.f);
        REQUIRE(position->getZ(i * 3 + 2) == 1.f);
    }
    // the face on the last line, which has no newline
    CHECK(position->getX(triangles * 3) == 0.f);
    CHECK(position->getY(triangles * 3 + 1) == 1.f);
}

TEST_CASE("OBJLoader gives a mesh for every object of a file") {

    // Every o and g line only renamed the first object, which took all the faces.
    const auto group = loadObj("threepp_obj_objects.obj",
                               "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                               "o body\nf 1 2 3\nf 2 4 3\n"
                               "g the door\nf 1 2 3\n"
                               "o nothing\n"
                               "o wheel\nf 2 4 3\n");
    REQUIRE(group);
    REQUIRE(group->children.size() == 3);

    const auto check = [&](const std::string& name, int vertices, float firstX) {
        INFO(name);
        auto* object = group->getObjectByName(name);
        REQUIRE(object);
        const auto* position = object->as<Mesh>()->geometry()->getAttribute<float>("position");
        CHECK(position->count() == vertices);
        CHECK(position->getX(0) == firstX);
    };
    check("body", 6, 0);
    check("the door", 3, 0);
    check("wheel", 3, 1);
}

TEST_CASE("OBJLoader keeps faces before the first o line, and those of a g without a name") {

    const auto group = loadObj("threepp_obj_bare_g.obj",
                               "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                               "f 1 2 3\n"
                               "o first\nf 1 2 3\n"
                               "g\nf 1 2 3\n"
                               "o last\nf 1 2 3\n");
    REQUIRE(group);
    REQUIRE(group->children.size() == 3);
    CHECK(group->children[0]->name == "first");// the first name goes to what was there, as in three.js
    CHECK(group->children[0]->as<Mesh>()->geometry()->getAttribute<float>("position")->count() == 6);
    CHECK(group->children[1]->name.empty());
    CHECK(group->children[2]->name == "last");
}

TEST_CASE("OBJLoader keeps the attributes of an object beside one that has none") {

    const auto group = loadObj("threepp_obj_mixed.obj",
                               "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                               "vt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n"
                               "o textured\nf 1/1/1 2/2/1 3/3/1\n"
                               "o plain\nf 1 2 3\n"
                               "o edge\nl 1 2\n");
    REQUIRE(group);
    REQUIRE(group->children.size() == 3);

    auto* textured = group->getObjectByName("textured")->as<Mesh>();
    REQUIRE(textured);
    CHECK_FALSE(textured->is<LineSegments>());
    CHECK(textured->geometry()->hasAttribute("uv"));

    auto* plain = group->getObjectByName("plain")->as<Mesh>();
    REQUIRE(plain);
    CHECK_FALSE(plain->geometry()->hasAttribute("uv"));

    CHECK(group->getObjectByName("edge")->is<LineSegments>());
}

TEST_CASE("OBJLoader carries the material and the smoothing into the next object") {

    // A usemtl or s line holds until the next one, also across o and g lines.
    const auto group = loadObj("threepp_obj_carry.obj",
                               "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
                               "o a\ns off\nusemtl red\nf 1 2 3\nf 1 2 3\nf 1 2 3\n"
                               "o b\nf 1 2 3\n"
                               "o c\nusemtl blue\nf 1 2 3\n"
                               "o d\nf 1 2 3\ns 1\nusemtl green\nf 1 2 3\nf 1 2 3\n"
                               "o e\ns off\nf 1 2 3\n");
    REQUIRE(group);
    REQUIRE(group->children.size() == 5);

    struct Part {
        std::string material;
        int start, count;// in vertices
        bool flat;
    };
    const auto check = [&](const std::string& name, const std::vector<Part>& parts) {
        INFO(name);
        auto* mesh = group->getObjectByName(name)->as<Mesh>();
        REQUIRE(mesh);
        const auto& materials = mesh->materials();
        const auto& groups = mesh->geometry()->groups;
        REQUIRE(materials.size() == parts.size());
        REQUIRE(groups.size() == parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            INFO(i);
            CHECK(materials[i]->name == parts[i].material);
            CHECK(materials[i]->as<MeshPhongMaterial>()->flatShading == parts[i].flat);
            CHECK(groups[i].start == parts[i].start);
            CHECK(groups[i].count == parts[i].count);
            CHECK(groups[i].materialIndex == i);
        }
    };
    check("a", {{"red", 0, 9, true}});
    check("b", {{"red", 0, 3, true}});
    check("c", {{"blue", 0, 3, true}});
    check("d", {{"blue", 0, 3, false}, {"green", 3, 6, false}});
    check("e", {{"green", 0, 3, true}});
}
