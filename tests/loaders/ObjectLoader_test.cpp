
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/animation/AnimationClip.hpp"
#include "threepp/animation/tracks/QuaternionKeyframeTrack.hpp"
#include "threepp/animation/tracks/VectorKeyframeTrack.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/loaders/ObjectExporter.hpp"
#include "threepp/loaders/ObjectLoader.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshLambertMaterial.hpp"
#include "threepp/materials/MeshPhongMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ZipWriter.hpp"

#include "external/nlohmann/nlohmann/json.hpp"

#include "tiny_png.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace threepp;
using Catch::Matchers::WithinAbs;

namespace {

    std::vector<unsigned char> fileBytes(const std::filesystem::path& path) {

        std::ifstream in(path, std::ios::binary);
        return std::vector<unsigned char>{std::istreambuf_iterator<char>(in),
                                          std::istreambuf_iterator<char>()};
    }

    template<class T = Object3D>
    T* findByUuid(Object3D& root, const std::string& uuid) {

        T* found = nullptr;
        root.traverse([&](Object3D& o) {
            if (!found && o.uuid == uuid) found = dynamic_cast<T*>(&o);
        });
        return found;
    }

    std::shared_ptr<BufferGeometry> makeDataGeometry() {

        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(
                                                   std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(
                                             std::vector<float>{0, 0, 1, 0, 1, 1, 0, 1}, 2));
        geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 2, 3, 0});
        geometry->addGroup(0, 3, 0);
        geometry->addGroup(3, 3, 1);
        geometry->computeBoundingSphere();

        return geometry;
    }

    // A geometry whose normal/uv/color attributes compressAttributes() will
    // narrow: normals are unit length, uvs and colours sit inside [0,1].
    std::shared_ptr<BufferGeometry> makeCompressibleGeometry() {

        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(
                                                   std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0}, 3));
        geometry->setAttribute("normal", FloatBufferAttribute::create(
                                                 std::vector<float>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1}, 3));
        geometry->setAttribute("uv", FloatBufferAttribute::create(
                                             std::vector<float>{0, 0, 1, 0, 1, 1, 0, 1}, 2));
        geometry->setAttribute("color", FloatBufferAttribute::create(
                                                std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0}, 3));
        geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 2, 3, 0});

        return geometry;
    }

    template<class T>
    std::vector<T> storedArray(const BufferAttribute* attribute) {

        const auto* typed = dynamic_cast<const TypedBufferAttribute<T>*>(attribute);
        REQUIRE(typed != nullptr);
        return typed->array();
    }

    // The single geometry entry of an exported document, in its data form.
    nlohmann::json geometryData(const std::string& text) {

        const auto doc = nlohmann::json::parse(text);
        REQUIRE(doc.contains("geometries"));
        REQUIRE(doc["geometries"].size() == 1);
        REQUIRE(doc["geometries"][0].contains("data"));
        return doc["geometries"][0]["data"];
    }

    std::string threejsDocWithAttribute(const std::string& type, const std::string& array,
                                        int itemSize, const std::string& normalized = "false") {

        return R"({
            "metadata": { "version": 4.5, "type": "Object" },
            "geometries": [ { "uuid": "G", "type": "BufferGeometry", "data": { "attributes": {
                "custom": { "type": ")" +
               type + R"(", "array": )" + array +
               R"(, "itemSize": )" + std::to_string(itemSize) +
               R"(, "normalized": )" + normalized + R"( } } } } ],
            "materials": [ { "uuid": "M", "type": "MeshStandardMaterial" } ],
            "object": {
                "uuid": "ROOT", "type": "Mesh", "layers": 1,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "geometry": "G", "material": "M"
            }
        })";
    }

}// namespace


TEST_CASE("Object JSON round-trip preserves a mixed scene") {

    auto scene = Scene::create();
    scene->name = "root";
    scene->background = Background(Color(0x203040));
    scene->fog = Fog(Color(0x445566), 5.f, 250.f);
    const HeightFog layer{0.01f, 2.f, 30.f, 0.25f, 9.f, 200.f, 3.f};
    scene->heightFog = layer;
    scene->userData["label"] = std::string("demo");
    scene->userData["count"] = 7;
    scene->userData["enabled"] = true;
    scene->userData["scale"] = 1.5;

    auto group = Group::create();
    group->name = "group";
    group->position.set(1, 2, 3);
    group->scale.set(2, 2, 2);
    group->renderOrder = 3;
    scene->add(group);

    auto boxMaterial = MeshStandardMaterial::create();
    boxMaterial->color = Color(0xff8800);
    boxMaterial->roughness = 0.375f;
    boxMaterial->metalness = 0.625f;
    boxMaterial->name = "boxMaterial";

    auto box = Mesh::create(BoxGeometry::create(2, 3, 4, 2, 1, 3), boxMaterial);
    box->name = "box";
    box->castShadow = true;
    box->setRayShadowDistance(80.f);
    box->setRayShadowStandIn(true);
    box->position.set(-1, 0.5f, 2);
    group->add(box);

    auto dataMesh = Mesh::create(makeDataGeometry(), MeshStandardMaterial::create());
    dataMesh->name = "dataMesh";
    scene->add(dataMesh);

    auto instanced = InstancedMesh::create(BoxGeometry::create(), MeshStandardMaterial::create(), 3);
    instanced->name = "instanced";
    for (unsigned i = 0; i < 3; ++i) {
        Matrix4 m;
        m.setPosition(static_cast<float>(i), static_cast<float>(i) * 2, 0);
        instanced->setMatrixAt(i, m);
        instanced->setColorAt(i, Color(0.25f * static_cast<float>(i), 0.5f, 1.f));
    }
    scene->add(instanced);

    // skinned mesh + skeleton
    auto boneA = Bone::create();
    boneA->name = "boneA";
    auto boneB = Bone::create();
    boneB->name = "boneB";
    boneB->position.set(0, 1, 0);
    boneA->add(boneB);

    auto skinned = SkinnedMesh::create(makeDataGeometry(), MeshStandardMaterial::create());
    skinned->name = "skinned";
    skinned->add(boneA);
    auto skeleton = Skeleton::create({boneA, boneB});
    skinned->bind(skeleton);
    scene->add(skinned);

    auto line = Line::create(makeDataGeometry(), LineBasicMaterial::create());
    line->name = "line";
    line->renderOrder = -2;
    scene->add(line);

    auto points = Points::create(makeDataGeometry(), PointsMaterial::create());
    points->name = "points";
    scene->add(points);

    auto sprite = Sprite::create(SpriteMaterial::create());
    sprite->name = "sprite";
    scene->add(sprite);

    auto lod = LOD::create();
    lod->name = "lod";
    auto lodNear = Mesh::create(BoxGeometry::create(), MeshStandardMaterial::create());
    auto lodFar = Mesh::create(BoxGeometry::create(), MeshStandardMaterial::create());
    lod->addLevel(lodNear, 0.f);
    lod->addLevel(lodFar, 25.f, 0.1f);
    scene->add(lod);

    auto camera = PerspectiveCamera::create(42.5f, 1.75f, 0.25f, 900.f);
    camera->name = "camera";
    camera->zoom = 1.25f;
    camera->filmGauge = 24.f;
    camera->filmOffset = 1.5f;
    scene->add(camera);

    auto dirLight = DirectionalLight::create(Color(0xffeecc), 0.85f);
    dirLight->name = "sun";
    dirLight->castShadow = true;
    dirLight->shadow->bias = -0.0015f;
    dirLight->shadow->radius = 3.f;
    dirLight->shadow->mapSize.set(1024, 512);
    scene->add(dirLight);

    auto ambient = AmbientLight::create(Color(0x223344), 0.4f);
    ambient->name = "ambient";
    scene->add(ambient);

    auto clip = std::make_shared<AnimationClip>(
            "spin", 2.f,
            std::vector<std::shared_ptr<KeyframeTrack>>{
                    std::make_shared<VectorKeyframeTrack>(
                            "group.position", std::vector<float>{0.f, 1.f, 2.f},
                            std::vector<float>{0, 0, 0, 1, 2, 3, 0, 4, 0}),
                    std::make_shared<QuaternionKeyframeTrack>(
                            "group.quaternion", std::vector<float>{0.f, 2.f},
                            std::vector<float>{0, 0, 0, 1, 0, 1, 0, 0})});
    scene->animations.push_back(clip);

    // capture pre-export identities
    const auto sceneUuid = scene->uuid;
    const auto boxUuid = box->uuid;
    const auto boxMaterialUuid = boxMaterial->uuid();
    const auto dataGeometryUuid = dataMesh->geometry()->uuid;
    const auto skeletonUuid = skeleton->uuid();
    const auto lodNearUuid = lodNear->uuid;
    const auto lodFarUuid = lodFar->uuid;

    ObjectExporter exporter;
    const auto text = exporter.toJson(*scene);

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);

    SECTION("scene identity, fog, background and userData") {

        auto* parsedScene = parsed->as<Scene>();
        REQUIRE(parsedScene != nullptr);
        CHECK(parsedScene->uuid == sceneUuid);
        CHECK(parsedScene->name == "root");

        REQUIRE(parsedScene->background.isColor());
        CHECK(parsedScene->background.color().getHex() == 0x203040);

        REQUIRE(parsedScene->fog.has_value());
        REQUIRE(std::holds_alternative<Fog>(*parsedScene->fog));
        const auto& fog = std::get<Fog>(*parsedScene->fog);
        CHECK(fog.color.getHex() == 0x445566);
        CHECK_THAT(fog.nearPlane, WithinAbs(5.f, 1e-5));
        CHECK_THAT(fog.farPlane, WithinAbs(250.f, 1e-5));
        CHECK(parsedScene->heightFog == layer);

        CHECK(std::any_cast<std::string>(parsedScene->userData.at("label")) == "demo");
        CHECK(std::any_cast<int>(parsedScene->userData.at("count")) == 7);
        CHECK(std::any_cast<bool>(parsedScene->userData.at("enabled")) == true);
        CHECK_THAT(std::any_cast<double>(parsedScene->userData.at("scale")), WithinAbs(1.5, 1e-9));
    }

    SECTION("transforms decompose back to position/quaternion/scale") {

        auto* parsedGroup = parsed->getObjectByName("group");
        REQUIRE(parsedGroup != nullptr);
        CHECK_THAT(parsedGroup->position.x, WithinAbs(1.f, 1e-5));
        CHECK_THAT(parsedGroup->position.y, WithinAbs(2.f, 1e-5));
        CHECK_THAT(parsedGroup->position.z, WithinAbs(3.f, 1e-5));
        CHECK_THAT(parsedGroup->scale.x, WithinAbs(2.f, 1e-5));
        CHECK(parsedGroup->renderOrder == 3);

        auto* parsedLine = parsed->getObjectByName("line");
        REQUIRE(parsedLine != nullptr);
        CHECK(parsedLine->renderOrder == -2);

        auto* parsedBox = findByUuid<Mesh>(*parsed, boxUuid);
        REQUIRE(parsedBox != nullptr);
        CHECK(parsedBox->castShadow);
        CHECK(parsedBox->rayShadowDistance() == 80.f);
        CHECK(parsedBox->rayShadowStandIn());
        CHECK(parsedBox->rayShadowFrom() == 0.f);
        CHECK_THAT(parsedBox->position.x, WithinAbs(-1.f, 1e-5));
        CHECK_THAT(parsedBox->position.y, WithinAbs(0.5f, 1e-5));
        CHECK_THAT(parsedBox->position.z, WithinAbs(2.f, 1e-5));
    }

    SECTION("parametric geometry and material parameters") {

        auto* parsedBox = findByUuid<Mesh>(*parsed, boxUuid);
        REQUIRE(parsedBox != nullptr);

        auto geometry = std::dynamic_pointer_cast<BoxGeometry>(parsedBox->geometry());
        REQUIRE(geometry != nullptr);
        CHECK(geometry->type() == "BoxGeometry");
        CHECK_THAT(geometry->width, WithinAbs(2.f, 1e-5));
        CHECK_THAT(geometry->height, WithinAbs(3.f, 1e-5));
        CHECK_THAT(geometry->depth, WithinAbs(4.f, 1e-5));
        CHECK(geometry->parameters.widthSegments == 2);
        CHECK(geometry->parameters.depthSegments == 3);

        auto* material = parsedBox->materialAs<MeshStandardMaterial>();
        REQUIRE(material != nullptr);
        CHECK(material->uuid() == boxMaterialUuid);
        CHECK(material->name == "boxMaterial");
        CHECK(material->color.getHex() == 0xff8800);
        CHECK_THAT(material->roughness, WithinAbs(0.375f, 1e-6));
        CHECK_THAT(material->metalness, WithinAbs(0.625f, 1e-6));
    }

    SECTION("data-form geometry arrays are byte-equal") {

        auto* parsedMesh = parsed->getObjectByName("dataMesh");
        REQUIRE(parsedMesh != nullptr);

        auto geometry = parsedMesh->geometry();
        REQUIRE(geometry != nullptr);
        CHECK(geometry->uuid == dataGeometryUuid);

        const auto* position = geometry->getAttribute<float>("position");
        REQUIRE(position != nullptr);
        CHECK(position->itemSize() == 3);
        CHECK(position->array() == std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0});

        const auto* uv = geometry->getAttribute<float>("uv");
        REQUIRE(uv != nullptr);
        CHECK(uv->array() == std::vector<float>{0, 0, 1, 0, 1, 1, 0, 1});

        REQUIRE(geometry->hasIndex());
        CHECK(geometry->getIndex()->array() == std::vector<unsigned int>{0, 1, 2, 2, 3, 0});

        REQUIRE(geometry->groups.size() == 2);
        CHECK(geometry->groups[1].start == 3);
        CHECK(geometry->groups[1].count == 3);
        CHECK(geometry->groups[1].materialIndex == 1);

        REQUIRE(geometry->boundingSphere.has_value());
        CHECK(geometry->boundingSphere->radius > 0.f);
    }

    SECTION("instanced matrices and colors") {

        auto* parsedInstanced = dynamic_cast<InstancedMesh*>(parsed->getObjectByName("instanced"));
        REQUIRE(parsedInstanced != nullptr);
        CHECK(parsedInstanced->count() == 3);

        Matrix4 m;
        parsedInstanced->getMatrixAt(2, m);
        CHECK_THAT(m.elements[12], WithinAbs(2.f, 1e-5));
        CHECK_THAT(m.elements[13], WithinAbs(4.f, 1e-5));

        REQUIRE(parsedInstanced->instanceColor() != nullptr);
        Color c;
        parsedInstanced->getColorAt(1, c);
        CHECK_THAT(c.r, WithinAbs(0.25f, 1e-5));
        CHECK_THAT(c.g, WithinAbs(0.5f, 1e-5));
        CHECK_THAT(c.b, WithinAbs(1.f, 1e-5));
    }

    SECTION("every resource keeps its uuid") {

        // An editor keys selection and undo off uuids, so identity must survive
        // for objects AND for every shared resource map.
        auto* parsedBox = findByUuid<Mesh>(*parsed, boxUuid);
        REQUIRE(parsedBox != nullptr);
        CHECK(parsedBox->geometry()->uuid == box->geometry()->uuid);
        CHECK(parsedBox->material()->uuid() == boxMaterialUuid);

        CHECK(parsed->getObjectByName("dataMesh")->geometry()->uuid == dataGeometryUuid);
        CHECK(findByUuid(*parsed, lodNearUuid) != nullptr);
        CHECK(findByUuid(*parsed, lodFarUuid) != nullptr);
        CHECK(findByUuid(*parsed, boneA->uuid) != nullptr);
        CHECK(findByUuid(*parsed, boneB->uuid) != nullptr);

        auto* parsedSkinned = dynamic_cast<SkinnedMesh*>(parsed->getObjectByName("skinned"));
        REQUIRE(parsedSkinned != nullptr);
        CHECK(parsedSkinned->skeleton->uuid() == skeletonUuid);

        REQUIRE(parsed->animations.size() == 1);
        CHECK(parsed->animations.front()->uuid() == clip->uuid());

        auto* sun = dynamic_cast<DirectionalLight*>(parsed->getObjectByName("sun"));
        REQUIRE(sun != nullptr);
        CHECK(sun->shadow->camera->uuid == dirLight->shadow->camera->uuid);
    }

    SECTION("export is deterministic") {

        ObjectExporter first;
        ObjectExporter second;
        CHECK(first.toJson(*scene) == second.toJson(*scene));
        CHECK(first.toJson(*scene) == text);
        CHECK(first.warnings().empty());
    }

    SECTION("skeleton rebinds to the parsed bones") {

        auto* parsedSkinned = dynamic_cast<SkinnedMesh*>(parsed->getObjectByName("skinned"));
        REQUIRE(parsedSkinned != nullptr);
        REQUIRE(parsedSkinned->skeleton != nullptr);
        CHECK(parsedSkinned->skeleton->uuid() == skeletonUuid);
        REQUIRE(parsedSkinned->skeleton->bones.size() == 2);
        CHECK(parsedSkinned->skeleton->bones[0]->name == "boneA");
        CHECK(parsedSkinned->skeleton->bones[1]->name == "boneB");
        CHECK(parsedSkinned->bindMode == SkinnedMesh::BindMode::Attached);
    }

    SECTION("LOD levels keep their objects and distances") {

        auto* parsedLod = dynamic_cast<LOD*>(parsed->getObjectByName("lod"));
        REQUIRE(parsedLod != nullptr);
        REQUIRE(parsedLod->getLevels().size() == 2);
        CHECK(parsedLod->getLevels()[0].object->uuid == lodNearUuid);
        CHECK_THAT(parsedLod->getLevels()[0].distance, WithinAbs(0.f, 1e-6));
        CHECK(parsedLod->getLevels()[1].object->uuid == lodFarUuid);
        CHECK_THAT(parsedLod->getLevels()[1].distance, WithinAbs(25.f, 1e-6));
        CHECK_THAT(parsedLod->getLevels()[0].hysteresis, WithinAbs(0.f, 1e-6));
        CHECK_THAT(parsedLod->getLevels()[1].hysteresis, WithinAbs(0.1f, 1e-6));
        CHECK(parsedLod->children.size() == 2);
    }

    SECTION("camera and light parameters") {

        auto* parsedCamera = dynamic_cast<PerspectiveCamera*>(parsed->getObjectByName("camera"));
        REQUIRE(parsedCamera != nullptr);
        CHECK_THAT(parsedCamera->fov, WithinAbs(42.5f, 1e-5));
        CHECK_THAT(parsedCamera->aspect, WithinAbs(1.75f, 1e-5));
        CHECK_THAT(parsedCamera->nearPlane, WithinAbs(0.25f, 1e-5));
        CHECK_THAT(parsedCamera->farPlane, WithinAbs(900.f, 1e-3));
        CHECK_THAT(parsedCamera->zoom, WithinAbs(1.25f, 1e-5));
        CHECK_THAT(parsedCamera->filmGauge, WithinAbs(24.f, 1e-5));
        CHECK_THAT(parsedCamera->filmOffset, WithinAbs(1.5f, 1e-5));

        auto* sun = dynamic_cast<DirectionalLight*>(parsed->getObjectByName("sun"));
        REQUIRE(sun != nullptr);
        CHECK(sun->color.getHex() == 0xffeecc);
        CHECK_THAT(sun->intensity, WithinAbs(0.85f, 1e-5));
        CHECK(sun->castShadow);
        CHECK_THAT(sun->shadow->bias, WithinAbs(-0.0015f, 1e-7));
        CHECK_THAT(sun->shadow->radius, WithinAbs(3.f, 1e-6));
        CHECK_THAT(sun->shadow->mapSize.x, WithinAbs(1024.f, 1e-6));
        CHECK_THAT(sun->shadow->mapSize.y, WithinAbs(512.f, 1e-6));

        auto* parsedAmbient = dynamic_cast<AmbientLight*>(parsed->getObjectByName("ambient"));
        REQUIRE(parsedAmbient != nullptr);
        CHECK(parsedAmbient->color.getHex() == 0x223344);
        CHECK_THAT(parsedAmbient->intensity, WithinAbs(0.4f, 1e-5));
    }

    SECTION("line, points and sprite survive") {

        CHECK(dynamic_cast<Line*>(parsed->getObjectByName("line")) != nullptr);
        CHECK(dynamic_cast<Points*>(parsed->getObjectByName("points")) != nullptr);
        auto* parsedSprite = dynamic_cast<Sprite*>(parsed->getObjectByName("sprite"));
        REQUIRE(parsedSprite != nullptr);
        CHECK(parsedSprite->material() != nullptr);
    }

    SECTION("animation clip tracks are value-equal") {

        REQUIRE(parsed->animations.size() == 1);
        const auto& parsedClip = parsed->animations.front();
        CHECK(parsedClip->uuid() == clip->uuid());
        CHECK(parsedClip->name() == "spin");
        CHECK_THAT(parsedClip->getDuration(), WithinAbs(2.f, 1e-6));

        REQUIRE(parsedClip->getTracks().size() == 2);

        const auto& vec = parsedClip->getTracks()[0];
        CHECK(vec->ValueTypeName() == "vector");
        CHECK(vec->getName() == "group.position");
        CHECK(vec->getTimes() == std::vector<float>{0.f, 1.f, 2.f});
        CHECK(vec->getValues() == std::vector<float>{0, 0, 0, 1, 2, 3, 0, 4, 0});

        const auto& quat = parsedClip->getTracks()[1];
        CHECK(quat->ValueTypeName() == "quaternion");
        CHECK(quat->getTimes() == std::vector<float>{0.f, 2.f});
        CHECK(quat->getValues() == std::vector<float>{0, 0, 0, 1, 0, 1, 0, 0});
    }
}


TEST_CASE("A subtree exports on its own with just the resources it references") {

    auto scene = Scene::create();

    auto keptMaterial = MeshStandardMaterial::create();
    keptMaterial->color = Color(0x00ff00);

    auto group = Group::create();
    group->name = "subtree";
    group->position.set(4, 5, 6);
    auto child = Mesh::create(BoxGeometry::create(1, 2, 3), keptMaterial);
    child->name = "child";
    group->add(child);
    scene->add(group);

    // a sibling whose resources must NOT end up in the subtree document
    auto siblingMaterial = MeshStandardMaterial::create();
    auto sibling = Mesh::create(SphereGeometry::create(), siblingMaterial);
    scene->add(sibling);

    ObjectExporter exporter;
    const auto text = exporter.toJson(*group);

    CHECK(text.find(siblingMaterial->uuid()) == std::string::npos);
    CHECK(text.find(sibling->geometry()->uuid) == std::string::npos);

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    CHECK(parsed->uuid == group->uuid);
    CHECK(parsed->name == "subtree");
    CHECK(parsed->parent == nullptr);
    CHECK_THAT(parsed->position.x, WithinAbs(4.f, 1e-5));

    REQUIRE(parsed->children.size() == 1);
    auto* parsedChild = parsed->children.front();
    CHECK(parsedChild->uuid == child->uuid);
    CHECK(parsedChild->geometry()->uuid == child->geometry()->uuid);
    CHECK(parsedChild->material()->uuid() == keptMaterial->uuid());
    CHECK(parsedChild->materialAs<MeshStandardMaterial>()->color.getHex() == 0x00ff00);
}


TEST_CASE("Lossy cases are reported through warnings()") {

    SECTION("export reports userData it cannot represent and imageless textures") {

        auto mesh = Mesh::create(BoxGeometry::create(), MeshStandardMaterial::create());
        mesh->userData["ok"] = 3;
        mesh->userData["nope"] = Vector3(1, 2, 3);
        mesh->materialAs<MeshStandardMaterial>()->map = Texture::create();

        ObjectExporter exporter;
        const auto text = exporter.toJson(*mesh);

        REQUIRE(exporter.warnings().size() == 2);
        const auto joined = exporter.warnings()[0] + "|" + exporter.warnings()[1];
        CHECK(joined.find("nope") != std::string::npos);
        CHECK(joined.find("no CPU-side image data") != std::string::npos);

        // a clean export leaves the list empty
        auto clean = Mesh::create(BoxGeometry::create(), MeshStandardMaterial::create());
        CHECK(exporter.toJson(*clean).size() > 0);
        CHECK(exporter.warnings().empty());
    }

    SECTION("import reports unknown types and dangling references") {

        const std::string text = R"({
            "metadata": { "version": 4.5, "type": "Object" },
            "object": {
                "uuid": "ROOT", "type": "Mesh", "layers": 1,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "geometry": "MISSING", "material": "ALSO-MISSING",
                "children": [
                    { "uuid": "X", "type": "NotAThing", "layers": 1,
                      "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1] }
                ]
            }
        })";

        ObjectLoader loader;
        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);
        REQUIRE(loader.warnings().size() == 3);

        std::string joined;
        for (const auto& w : loader.warnings()) joined += w + "|";
        CHECK(joined.find("undefined geometry 'MISSING'") != std::string::npos);
        CHECK(joined.find("undefined material 'ALSO-MISSING'") != std::string::npos);
        CHECK(joined.find("unsupported object type 'NotAThing'") != std::string::npos);
    }

    SECTION("malformed input is reported rather than thrown") {

        ObjectLoader loader;
        CHECK(loader.parse("<not json>") == nullptr);
        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front() == "malformed JSON");

        CHECK(loader.parse("") == nullptr);
        CHECK(loader.parse("[1,2,3]") == nullptr);
        // valid JSON, but no object entry
        CHECK(loader.parse(R"({"metadata":{"version":4.5,"type":"Object"}})") == nullptr);
    }
}


TEST_CASE("Texture round-trip with embedded images") {

    // 2x2 RGBA, four distinct byte-exact pixels
    const std::vector<unsigned char> pixels{
            255, 0, 0, 255, /**/ 0, 255, 0, 128,
            0, 0, 255, 255, /**/ 17, 34, 51, 68};

    auto texture = DataTexture::create(pixels, 2, 2);
    texture->name = "swatch";
    texture->wrapS = TextureWrapping::MirroredRepeat;
    texture->wrapT = TextureWrapping::Repeat;
    texture->anisotropy = 8;
    texture->repeat.set(2.f, 3.f);
    texture->offset.set(0.25f, 0.5f);
    texture->center.set(0.5f, 0.5f);
    texture->rotation = 0.75f;
    texture->colorSpace = ColorSpace::sRGB;
    texture->flipY = false;// as a glTF texture is decoded

    auto material = MeshStandardMaterial::create();
    material->map = texture;

    auto mesh = Mesh::create(BoxGeometry::create(), material);
    mesh->name = "textured";

    ObjectExporter exporter;
    const auto text = exporter.toJson(*mesh);

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);

    auto* parsedMaterial = parsed->materialAs<MeshStandardMaterial>();
    REQUIRE(parsedMaterial != nullptr);
    REQUIRE(parsedMaterial->map != nullptr);

    const auto& parsedTexture = *parsedMaterial->map;
    CHECK(parsedTexture.uuid() == texture->uuid());
    CHECK(parsedTexture.name == "swatch");
    CHECK(parsedTexture.wrapS == TextureWrapping::MirroredRepeat);
    CHECK(parsedTexture.wrapT == TextureWrapping::Repeat);
    CHECK(parsedTexture.magFilter == Filter::Nearest);
    CHECK(parsedTexture.minFilter == Filter::Nearest);
    CHECK(parsedTexture.anisotropy == 8);
    CHECK(parsedTexture.colorSpace == ColorSpace::sRGB);
    CHECK(parsedTexture.unpackAlignment == 1);
    CHECK_FALSE(parsedTexture.flipY);
    CHECK_THAT(parsedTexture.repeat.x, WithinAbs(2.f, 1e-6));
    CHECK_THAT(parsedTexture.repeat.y, WithinAbs(3.f, 1e-6));
    CHECK_THAT(parsedTexture.offset.x, WithinAbs(0.25f, 1e-6));
    CHECK_THAT(parsedTexture.center.y, WithinAbs(0.5f, 1e-6));
    CHECK_THAT(parsedTexture.rotation, WithinAbs(0.75f, 1e-6));

    const auto& image = parsedTexture.image();
    CHECK(image.width() == 2);
    CHECK(image.height() == 2);
    CHECK(image.channels() == 4);
    CHECK(image.data<unsigned char>() == pixels);
}


TEST_CASE("three.js authored JSON parses with matching key names") {

    // Hand-authored in exactly the shape three.js r129 emits.
    const std::string threeJson = R"({
        "metadata": { "version": 4.5, "type": "Object", "generator": "Object3D.toJSON" },
        "geometries": [
            {
                "uuid": "GEOMETRY-1",
                "type": "BoxGeometry",
                "width": 2, "height": 3, "depth": 4,
                "widthSegments": 1, "heightSegments": 1, "depthSegments": 1
            }
        ],
        "materials": [
            {
                "uuid": "MATERIAL-1",
                "type": "MeshStandardMaterial",
                "color": 11579568,
                "roughness": 0.5,
                "metalness": 0.25,
                "emissive": 0,
                "envMapIntensity": 1,
                "depthFunc": 3, "depthTest": true, "depthWrite": true, "colorWrite": true,
                "stencilWrite": false, "stencilWriteMask": 255, "stencilFunc": 519,
                "stencilRef": 0, "stencilFuncMask": 255,
                "stencilFail": 7680, "stencilZFail": 7680, "stencilZPass": 7680
            }
        ],
        "object": {
            "uuid": "SCENE-1",
            "type": "Scene",
            "name": "Scene",
            "layers": 1,
            "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
            "background": 1118481,
            "children": [
                {
                    "uuid": "MESH-1",
                    "type": "Mesh",
                    "name": "Box",
                    "layers": 1,
                    "castShadow": true,
                    "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 1,2,3,1],
                    "geometry": "GEOMETRY-1",
                    "material": "MATERIAL-1"
                },
                {
                    "uuid": "LIGHT-1",
                    "type": "PointLight",
                    "name": "PointLight",
                    "layers": 1,
                    "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,5,0,1],
                    "color": 16777215,
                    "intensity": 0.8,
                    "distance": 12,
                    "decay": 2,
                    "shadow": {
                        "bias": -0.002,
                        "mapSize": [1024, 1024],
                        "camera": {
                            "uuid": "SHADOWCAM-1",
                            "type": "PerspectiveCamera",
                            "layers": 1,
                            "fov": 90, "zoom": 1, "near": 0.5, "far": 500,
                            "focus": 10, "aspect": 1, "filmGauge": 35, "filmOffset": 0
                        }
                    }
                },
                {
                    "uuid": "CAMERA-1",
                    "type": "PerspectiveCamera",
                    "name": "Camera",
                    "layers": 1,
                    "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,10,1],
                    "fov": 50, "zoom": 1, "near": 0.01, "far": 1000,
                    "focus": 10, "aspect": 1.5, "filmGauge": 35, "filmOffset": 0
                }
            ]
        }
    })";

    ObjectLoader loader;
    auto parsed = loader.parse(threeJson);
    REQUIRE(parsed != nullptr);

    auto* scene = parsed->as<Scene>();
    REQUIRE(scene != nullptr);
    CHECK(scene->uuid == "SCENE-1");
    REQUIRE(scene->background.isColor());
    CHECK(scene->background.color().getHex() == 0x111111);
    REQUIRE(scene->children.size() == 3);

    auto* mesh = findByUuid<Mesh>(*parsed, "MESH-1");
    REQUIRE(mesh != nullptr);
    CHECK(mesh->name == "Box");
    CHECK(mesh->castShadow);
    CHECK_THAT(mesh->position.x, WithinAbs(1.f, 1e-5));
    CHECK_THAT(mesh->position.y, WithinAbs(2.f, 1e-5));
    CHECK_THAT(mesh->position.z, WithinAbs(3.f, 1e-5));

    auto geometry = std::dynamic_pointer_cast<BoxGeometry>(mesh->geometry());
    REQUIRE(geometry != nullptr);
    CHECK_THAT(geometry->width, WithinAbs(2.f, 1e-5));
    CHECK_THAT(geometry->depth, WithinAbs(4.f, 1e-5));

    auto* material = mesh->materialAs<MeshStandardMaterial>();
    REQUIRE(material != nullptr);
    CHECK(material->color.getHex() == 0xb0b0b0);
    CHECK_THAT(material->roughness, WithinAbs(0.5f, 1e-6));
    CHECK_THAT(material->metalness, WithinAbs(0.25f, 1e-6));

    auto* light = findByUuid<PointLight>(*parsed, "LIGHT-1");
    REQUIRE(light != nullptr);
    CHECK_THAT(light->intensity, WithinAbs(0.8f, 1e-5));
    CHECK_THAT(light->distance, WithinAbs(12.f, 1e-5));
    CHECK_THAT(light->decay, WithinAbs(2.f, 1e-5));
    CHECK_THAT(light->shadow->bias, WithinAbs(-0.002f, 1e-7));
    CHECK_THAT(light->shadow->mapSize.x, WithinAbs(1024.f, 1e-6));

    auto* camera = findByUuid<PerspectiveCamera>(*parsed, "CAMERA-1");
    REQUIRE(camera != nullptr);
    CHECK_THAT(camera->fov, WithinAbs(50.f, 1e-5));
    CHECK_THAT(camera->aspect, WithinAbs(1.5f, 1e-5));
    CHECK_THAT(camera->nearPlane, WithinAbs(0.01f, 1e-6));
}


TEST_CASE("Parametric geometry survives export/import with its segment counts") {

    auto sphere = SphereGeometry::create(SphereGeometry::Params(2.5f, 24, 18, 0.25f, 3.f, 0.1f, 2.f));
    const auto originalTriangles = sphere->getIndex()->count() / 3;

    auto mesh = Mesh::create(sphere, MeshStandardMaterial::create());

    ObjectExporter exporter;
    ObjectLoader loader;
    auto parsed = loader.parse(exporter.toJson(*mesh));
    REQUIRE(parsed != nullptr);

    auto parsedGeometry = std::dynamic_pointer_cast<SphereGeometry>(parsed->geometry());
    REQUIRE(parsedGeometry != nullptr);
    CHECK(parsedGeometry->type() == "SphereGeometry");
    CHECK(parsedGeometry->uuid == sphere->uuid);
    CHECK_THAT(parsedGeometry->radius, WithinAbs(2.5f, 1e-5));
    CHECK(parsedGeometry->parameters.widthSegments == 24);
    CHECK(parsedGeometry->parameters.heightSegments == 18);
    CHECK_THAT(parsedGeometry->parameters.phiStart, WithinAbs(0.25f, 1e-5));
    CHECK_THAT(parsedGeometry->parameters.phiLength, WithinAbs(3.f, 1e-5));
    CHECK_THAT(parsedGeometry->parameters.thetaStart, WithinAbs(0.1f, 1e-5));
    CHECK_THAT(parsedGeometry->parameters.thetaLength, WithinAbs(2.f, 1e-5));

    REQUIRE(parsedGeometry->hasIndex());
    CHECK(parsedGeometry->getIndex()->count() / 3 == originalTriangles);
}


TEST_CASE("Unknown types are handled without crashing") {

    ObjectLoader loader;

    SECTION("an unknown type loads as an empty Object3D that keeps its place and children") {

        const std::string text = R"({
            "metadata": { "version": 4.5, "type": "Object" },
            "object": {
                "uuid": "ROOT", "type": "Group", "layers": 1,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "children": [
                    { "uuid": "WAT", "type": "TotallyUnknownObject", "name": "sky", "layers": 1,
                      "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 2,3,4,1],
                      "children": [
                        { "uuid": "UNDER", "type": "Group", "name": "under the sky", "layers": 1,
                          "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1] }
                      ] },
                    { "uuid": "OK", "type": "Group", "name": "kept", "layers": 1,
                      "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1] }
                ]
            }
        })";

        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);
        REQUIRE(parsed->children.size() == 2);
        const auto& placeholder = parsed->children.front();
        CHECK(placeholder->type() == "Object3D");
        CHECK(placeholder->name == "sky");
        CHECK(placeholder->uuid == "WAT");
        CHECK(placeholder->position.x == 2.f);
        CHECK(placeholder->position.z == 4.f);
        REQUIRE(placeholder->children.size() == 1);
        CHECK(placeholder->children.front()->name == "under the sky");
        CHECK(parsed->children.back()->name == "kept");

        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("unsupported object type 'TotallyUnknownObject'") != std::string::npos);
    }

    SECTION("unknown geometry and material types degrade gracefully") {

        const std::string text = R"({
            "metadata": { "version": 4.5, "type": "Object" },
            "geometries": [ { "uuid": "G", "type": "MysteryGeometry", "radius": 1 } ],
            "materials": [ { "uuid": "M", "type": "MysteryMaterial", "color": 255 } ],
            "object": {
                "uuid": "ROOT", "type": "Mesh", "layers": 1,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "geometry": "G", "material": "M"
            }
        })";

        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);
        // the unresolved geometry leaves the mesh with Mesh's empty default
        REQUIRE(parsed->geometry() != nullptr);
        CHECK(parsed->geometry()->getAttributes().empty());
        // three.js falls back to a default material rather than dropping the node
        REQUIRE(parsed->material() != nullptr);
        CHECK(parsed->material()->type() == "MeshStandardMaterial");
    }
}


TEST_CASE("Narrowed attributes round-trip bit-exact with their type and normalized flag") {

    auto geometry = makeCompressibleGeometry();
    REQUIRE(compressAttributes(*geometry) > 0);

    // Precondition: compressAttributes() actually narrowed the three attributes.
    REQUIRE(geometry->getAttribute("normal")->type() == AttributeType::Int16);
    REQUIRE(geometry->getAttribute("uv")->type() == AttributeType::UInt16);
    REQUIRE(geometry->getAttribute("color")->type() == AttributeType::UInt8);
    REQUIRE(geometry->getAttribute("position")->type() == AttributeType::Float);
    REQUIRE(geometry->getAttribute("normal")->normalized());
    REQUIRE(geometry->getAttribute("uv")->normalized());
    REQUIRE(geometry->getAttribute("color")->normalized());

    const auto normals = storedArray<std::int16_t>(geometry->getAttribute("normal"));
    const auto uvs = storedArray<std::uint16_t>(geometry->getAttribute("uv"));
    const auto colors = storedArray<std::uint8_t>(geometry->getAttribute("color"));
    const auto positions = storedArray<float>(geometry->getAttribute("position"));
    const auto indices = geometry->getIndex()->array();

    auto mesh = Mesh::create(geometry, MeshStandardMaterial::create());

    ObjectExporter exporter;
    const auto text = exporter.toJson(*mesh);

    SECTION("the emitted typed-array names are the three.js ones") {

        const auto data = geometryData(text);

        CHECK(data["attributes"]["position"]["type"] == "Float32Array");
        CHECK(data["attributes"]["normal"]["type"] == "Int16Array");
        CHECK(data["attributes"]["uv"]["type"] == "Uint16Array");
        CHECK(data["attributes"]["color"]["type"] == "Uint8Array");
        // The host-side index is always uint32; the uint16 index buffers are a
        // Vulkan device-side packing that never reaches the serializer.
        CHECK(data["index"]["type"] == "Uint32Array");

        // normalized is what declares the [0,1] / [-1,1] mapping - it must be
        // written, not inferred from the type.
        CHECK(data["attributes"]["normal"]["normalized"] == true);
        CHECK(data["attributes"]["uv"]["normalized"] == true);
        CHECK(data["attributes"]["color"]["normalized"] == true);
        CHECK(data["attributes"]["position"]["normalized"] == false);

        CHECK(data["attributes"]["normal"]["itemSize"] == 3);
        CHECK(data["attributes"]["uv"]["itemSize"] == 2);
        CHECK(data["attributes"]["color"]["itemSize"] == 3);

        // The stored integers go out raw, never denormalized.
        CHECK(data["attributes"]["normal"]["array"].get<std::vector<std::int16_t>>() == normals);
        CHECK(data["attributes"]["uv"]["array"].get<std::vector<std::uint16_t>>() == uvs);
        CHECK(data["attributes"]["color"]["array"].get<std::vector<std::uint8_t>>() == colors);
    }

    SECTION("importing restores the same scalar types and stored values") {

        ObjectLoader loader;
        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);
        CHECK(loader.warnings().empty());

        auto parsedGeometry = parsed->geometry();
        REQUIRE(parsedGeometry != nullptr);

        const auto* normal = parsedGeometry->getAttribute("normal");
        const auto* uv = parsedGeometry->getAttribute("uv");
        const auto* color = parsedGeometry->getAttribute("color");
        const auto* position = parsedGeometry->getAttribute("position");
        REQUIRE(normal != nullptr);
        REQUIRE(uv != nullptr);
        REQUIRE(color != nullptr);
        REQUIRE(position != nullptr);

        CHECK(normal->type() == AttributeType::Int16);
        CHECK(uv->type() == AttributeType::UInt16);
        CHECK(color->type() == AttributeType::UInt8);
        CHECK(position->type() == AttributeType::Float);

        CHECK(normal->normalized());
        CHECK(uv->normalized());
        CHECK(color->normalized());
        CHECK_FALSE(position->normalized());

        CHECK(normal->itemSize() == 3);
        CHECK(uv->itemSize() == 2);
        CHECK(color->itemSize() == 3);

        // Bit-exact: no decode/re-encode happened in either direction.
        CHECK(storedArray<std::int16_t>(normal) == normals);
        CHECK(storedArray<std::uint16_t>(uv) == uvs);
        CHECK(storedArray<std::uint8_t>(color) == colors);
        CHECK(storedArray<float>(position) == positions);

        REQUIRE(parsedGeometry->hasIndex());
        CHECK(parsedGeometry->getIndex()->array() == indices);
    }

    SECTION("a second round-trip is stable") {

        ObjectLoader loader;
        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);

        ObjectExporter again;
        CHECK(again.toJson(*parsed) == text);
    }
}


TEST_CASE("A raw (non-normalized) narrow attribute keeps its integers unscaled") {

    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(
                                               std::vector<float>{0, 0, 0, 1, 0, 0}, 3));
    // skinIndex is the canonical raw uint16 attribute - the values are bone
    // indices, so normalized stays false and 300 must come back as 300.
    geometry->setAttribute("skinIndex", Uint16BufferAttribute::create(
                                                std::vector<std::uint16_t>{0, 1, 300, 65535, 7, 8, 9, 10}, 4));

    auto mesh = Mesh::create(geometry, MeshStandardMaterial::create());

    ObjectExporter exporter;
    const auto text = exporter.toJson(*mesh);

    const auto data = geometryData(text);
    CHECK(data["attributes"]["skinIndex"]["type"] == "Uint16Array");
    CHECK(data["attributes"]["skinIndex"]["normalized"] == false);

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);

    const auto* skinIndex = parsed->geometry()->getAttribute("skinIndex");
    REQUIRE(skinIndex != nullptr);
    CHECK(skinIndex->type() == AttributeType::UInt16);
    CHECK_FALSE(skinIndex->normalized());
    CHECK(skinIndex->itemSize() == 4);
    CHECK(storedArray<std::uint16_t>(skinIndex) ==
          std::vector<std::uint16_t>{0, 1, 300, 65535, 7, 8, 9, 10});
}


TEST_CASE("threepp-only material fields survive the round-trip") {

    auto material = MeshStandardMaterial::create();
    material->textureAnimatedHint = true;
    material->morphTargets = true;
    material->morphNormals = true;
    material->detailRepeat = 3.5f;
    material->detailStrength = 0.25f;
    material->detailNormalScale = 0.75f;
    material->detailRoughStrength = 0.4f;
    material->translucency = 0.6f;
    material->translucencyColor = Color(0x22aa44);

    auto mesh = Mesh::create(makeDataGeometry(), material);

    ObjectExporter exporter;
    ObjectLoader loader;
    auto parsed = loader.parse(exporter.toJson(*mesh));
    REQUIRE(parsed != nullptr);

    auto parsedMaterial = std::dynamic_pointer_cast<MeshStandardMaterial>(parsed->material());
    REQUIRE(parsedMaterial != nullptr);

    CHECK(parsedMaterial->textureAnimatedHint);
    CHECK(parsedMaterial->morphTargets);
    CHECK(parsedMaterial->morphNormals);
    CHECK_THAT(parsedMaterial->detailRepeat, WithinAbs(3.5f, 1e-5));
    CHECK_THAT(parsedMaterial->detailStrength, WithinAbs(0.25f, 1e-5));
    CHECK_THAT(parsedMaterial->detailNormalScale, WithinAbs(0.75f, 1e-5));
    CHECK_THAT(parsedMaterial->detailRoughStrength, WithinAbs(0.4f, 1e-5));
    CHECK_THAT(parsedMaterial->translucency, WithinAbs(0.6f, 1e-5));
    CHECK(parsedMaterial->translucencyColor.getHex() == 0x22aa44);
}


TEST_CASE("Terrain splat material survives the round-trip") {

    // Regression: MaterialWithTerrainMaps was absent from both serializer
    // cascades, so a splat-terrain material saved to JSON/.tpz came back as a
    // plain standard material with every band map null.
    auto makeTexture = [](unsigned char v) {
        const std::vector<unsigned char> px(2 * 2 * 4, v);
        return DataTexture::create(px, 2, 2);
    };

    auto material = MeshStandardMaterial::create();
    material->terrainWeightMap = makeTexture(10);
    material->terrainNormalMap = makeTexture(20);
    material->terrainBandAlbedo[0] = makeTexture(30);
    material->terrainBandAlbedo[2] = makeTexture(40);// sparse on purpose — gaps must stay gaps
    material->terrainBandNormalRough[0] = makeTexture(50);
    material->terrainBandRepeat = {1.5f, 2.5f, 3.5f, 4.5f};
    material->terrainBandRoughness = {0.1f, 0.2f, 0.3f, 0.4f};
    material->terrainBandStrength = 0.8f;
    material->terrainBandNormalScale = 1.25f;
    material->terrainBandRoughStrength = 0.35f;
    material->terrainHeightBlend = 9.f;
    material->terrainBandFarTint[0] = Color(0.42f, 0.72f, 1.f);
    material->terrainBandFarTint[3] = Color(0.5f, 0.6f, 0.7f);
    material->terrainFarStart = 40.f;
    material->terrainFarEnd = 110.f;
    REQUIRE(material->terrainMapsActive());

    auto mesh = Mesh::create(makeDataGeometry(), material);

    ObjectExporter exporter;
    ObjectLoader loader;
    auto parsed = loader.parse(exporter.toJson(*mesh));
    REQUIRE(parsed != nullptr);

    auto parsedMaterial = std::dynamic_pointer_cast<MeshStandardMaterial>(parsed->material());
    REQUIRE(parsedMaterial != nullptr);

    REQUIRE(parsedMaterial->terrainWeightMap != nullptr);
    CHECK(parsedMaterial->terrainWeightMap->uuid() == material->terrainWeightMap->uuid());
    REQUIRE(parsedMaterial->terrainNormalMap != nullptr);
    REQUIRE(parsedMaterial->terrainBandAlbedo[0] != nullptr);
    CHECK(parsedMaterial->terrainBandAlbedo[1] == nullptr);
    REQUIRE(parsedMaterial->terrainBandAlbedo[2] != nullptr);
    CHECK(parsedMaterial->terrainBandAlbedo[2]->uuid() == material->terrainBandAlbedo[2]->uuid());
    CHECK(parsedMaterial->terrainBandAlbedo[3] == nullptr);
    REQUIRE(parsedMaterial->terrainBandNormalRough[0] != nullptr);
    CHECK(parsedMaterial->terrainBandNormalRough[1] == nullptr);

    CHECK_THAT(parsedMaterial->terrainBandRepeat[0], WithinAbs(1.5f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandRepeat[3], WithinAbs(4.5f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandRoughness[1], WithinAbs(0.2f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandStrength, WithinAbs(0.8f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandNormalScale, WithinAbs(1.25f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandRoughStrength, WithinAbs(0.35f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainHeightBlend, WithinAbs(9.f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandFarTint[0].r, WithinAbs(0.42f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandFarTint[0].g, WithinAbs(0.72f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainBandFarTint[1].r, WithinAbs(1.f, 1e-5));// an unset band stays white
    CHECK_THAT(parsedMaterial->terrainBandFarTint[3].b, WithinAbs(0.7f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainFarStart, WithinAbs(40.f, 1e-5));
    CHECK_THAT(parsedMaterial->terrainFarEnd, WithinAbs(110.f, 1e-5));

    CHECK(parsedMaterial->terrainMapsActive());
}


TEST_CASE("envMapIntensity round-trips on every env-map material, not just the standard ones") {

    // The field sits on the mixin, so the exporter writes it for all of them, but only the
    // standard materials name it in their own setValue.
    auto roundTrip = [](const std::shared_ptr<Material>& material) {
        auto* envMap = dynamic_cast<MaterialWithEnvMap*>(material.get());
        REQUIRE(envMap != nullptr);
        envMap->envMapIntensity = 0.35f;

        auto mesh = Mesh::create(makeDataGeometry(), material);

        ObjectExporter exporter;
        ObjectLoader loader;
        auto parsed = loader.parse(exporter.toJson(*mesh));
        REQUIRE(parsed != nullptr);

        auto* parsedEnvMap = parsed->materialAs<MaterialWithEnvMap>();
        REQUIRE(parsedEnvMap != nullptr);
        CHECK_THAT(parsedEnvMap->envMapIntensity, WithinAbs(0.35f, 1e-5));
    };

    SECTION("MeshBasicMaterial") { roundTrip(MeshBasicMaterial::create()); }
    SECTION("MeshLambertMaterial") { roundTrip(MeshLambertMaterial::create()); }
    SECTION("MeshPhongMaterial") { roundTrip(MeshPhongMaterial::create()); }
    SECTION("MeshStandardMaterial") { roundTrip(MeshStandardMaterial::create()); }
}


TEST_CASE("three.js typed-array names map onto threepp attribute types") {

    ObjectLoader loader;

    SECTION("Int8Array and Uint8Array are exact") {

        auto parsed = loader.parse(threejsDocWithAttribute("Int8Array", "[-128,0,127,-1]", 1));
        REQUIRE(parsed != nullptr);
        CHECK(loader.warnings().empty());

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::Int8);
        CHECK(storedArray<std::int8_t>(attribute) == std::vector<std::int8_t>{-128, 0, 127, -1});
    }

    SECTION("Int16Array keeps its sign and its normalized flag") {

        auto parsed = loader.parse(
                threejsDocWithAttribute("Int16Array", "[-32768,0,32767]", 3, "true"));
        REQUIRE(parsed != nullptr);
        CHECK(loader.warnings().empty());

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::Int16);
        CHECK(attribute->normalized());
        CHECK(storedArray<std::int16_t>(attribute) == std::vector<std::int16_t>{-32768, 0, 32767});
    }

    SECTION("Uint8ClampedArray is an exact alias of Uint8Array") {

        auto parsed = loader.parse(threejsDocWithAttribute("Uint8ClampedArray", "[0,128,255]", 3, "true"));
        REQUIRE(parsed != nullptr);
        // Exact - the stored bytes are identical, so no warning is due.
        CHECK(loader.warnings().empty());

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::UInt8);
        CHECK(attribute->normalized());
        CHECK(storedArray<std::uint8_t>(attribute) == std::vector<std::uint8_t>{0, 128, 255});
    }

    SECTION("Int32Array without negatives widens to UInt32, bit-exact, with a warning") {

        auto parsed = loader.parse(threejsDocWithAttribute("Int32Array", "[0,1,2147483647]", 1));
        REQUIRE(parsed != nullptr);

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::UInt32);
        CHECK(storedArray<unsigned int>(attribute) == std::vector<unsigned int>{0, 1, 2147483647});

        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("Int32Array") != std::string::npos);
        CHECK(loader.warnings().front().find("bit-exact") != std::string::npos);
    }

    SECTION("Int32Array with negatives falls back to Float32, with a warning") {

        auto parsed = loader.parse(threejsDocWithAttribute("Int32Array", "[-5,0,7]", 1));
        REQUIRE(parsed != nullptr);

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::Float);
        CHECK(storedArray<float>(attribute) == std::vector<float>{-5, 0, 7});

        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("Int32Array") != std::string::npos);
        CHECK(loader.warnings().front().find("negative") != std::string::npos);
    }

    SECTION("Float64Array narrows to Float32, with a warning") {

        auto parsed = loader.parse(threejsDocWithAttribute("Float64Array", "[0.5,-1.25,2.0]", 1));
        REQUIRE(parsed != nullptr);

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::Float);
        CHECK(storedArray<float>(attribute) == std::vector<float>{0.5f, -1.25f, 2.f});

        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("Float64Array") != std::string::npos);
    }

    SECTION("an unknown array name is read as float and warned about") {

        auto parsed = loader.parse(threejsDocWithAttribute("BigInt64Array", "[1,2,3]", 1));
        REQUIRE(parsed != nullptr);

        const auto* attribute = parsed->geometry()->getAttribute("custom");
        REQUIRE(attribute != nullptr);
        CHECK(attribute->type() == AttributeType::Float);

        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("BigInt64Array") != std::string::npos);
    }

    SECTION("a three.js Uint16Array index widens losslessly to threepp's uint32 index") {

        const std::string text = R"({
            "metadata": { "version": 4.5, "type": "Object" },
            "geometries": [ { "uuid": "G", "type": "BufferGeometry", "data": {
                "attributes": { "position": { "type": "Float32Array",
                    "array": [0,0,0, 1,0,0, 1,1,0], "itemSize": 3, "normalized": false } },
                "index": { "type": "Uint16Array", "array": [0,1,2,2,1,0] } } } ],
            "materials": [ { "uuid": "M", "type": "MeshStandardMaterial" } ],
            "object": {
                "uuid": "ROOT", "type": "Mesh", "layers": 1,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "geometry": "G", "material": "M"
            }
        })";

        auto parsed = loader.parse(text);
        REQUIRE(parsed != nullptr);

        REQUIRE(parsed->geometry()->hasIndex());
        CHECK(parsed->geometry()->getIndex()->array() ==
              std::vector<unsigned int>{0, 1, 2, 2, 1, 0});
    }
}


TEST_CASE("A REFERENCED image comes back the same way up it went in") {

    // The two `url` forms in an `images` entry are two different contracts:
    //
    //   data URI   the exporter wrote the texture's rows verbatim, so they are already in final
    //              order and must NOT be flipped on the way back (the embedded round-trip test
    //              above pins that, byte for byte).
    //   file path  ImageStorage::Reference stores the path the texture was originally loaded
    //              from. Re-reading it is an import, and every importer in the tree defaults to
    //              flipY = true.
    //
    // Both used to decode with flipY = false, so a Reference-mode save came back upside down.
    //
    // A P6 PPM because stb reads it and writing one by hand needs no encoder - and two rows of
    // different colours because row ORDER is the whole question.
    const auto dir = std::filesystem::temp_directory_path() / "threepp-objectloader-flip-test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "rows.ppm";
    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << "P6\n2 2\n255\n";
        const unsigned char rows[] = {
                255, 0, 0, /**/ 255, 0, 0,  // top row in the FILE: red
                0, 0, 255, /**/ 0, 0, 255,  // bottom row in the FILE: blue
        };
        out.write(reinterpret_cast<const char*>(rows), sizeof(rows));
    }

    TextureLoader textures;
    auto texture = textures.load(file);// flipY defaults to true, as everywhere else
    REQUIRE(texture != nullptr);
    const std::vector<unsigned char> original = texture->image().data<unsigned char>();
    REQUIRE(original.size() == 2 * 2 * 4);
    // The loader flipped it, so the first row in MEMORY is the file's last: blue.
    CHECK(original[2] == 255);
    CHECK(original[0] == 0);

    auto material = MeshStandardMaterial::create();
    material->map = texture;
    auto mesh = Mesh::create(BoxGeometry::create(), material);

    // Reference mode with no resourcePath writes an absolute path, which the loader resolves
    // without needing one of its own.
    ObjectExporterOptions options;
    options.images = ImageStorage::Reference;
    ObjectExporter exporter;
    const auto text = exporter.toJson(*mesh, options);
    REQUIRE(text.find("data:image") == std::string::npos);// it really did reference, not embed

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    auto* parsedMaterial = parsed->materialAs<MeshStandardMaterial>();
    REQUIRE(parsedMaterial != nullptr);
    REQUIRE(parsedMaterial->map != nullptr);

    CHECK(parsedMaterial->map->image().data<unsigned char>() == original);
}

TEST_CASE("A document that references its textures saves the same text after a load") {

    // A loaded texture did not get the path it was read from back, so the
    // second save could not reference it: it embedded a PNG instead.
    const auto dir = std::filesystem::temp_directory_path() / "threepp-objectloader-resave-test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "rows.ppm";
    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << "P6\n2 2\n255\n";
        const unsigned char rows[] = {
                255, 0, 0, /**/ 255, 0, 0,
                0, 0, 255, /**/ 0, 0, 255,
        };
        out.write(reinterpret_cast<const char*>(rows), sizeof(rows));
    }

    auto material = MeshStandardMaterial::create();
    material->map = TextureLoader().load(file);
    REQUIRE(material->map != nullptr);
    auto mesh = Mesh::create(BoxGeometry::create(), material);

    ObjectExporterOptions options;
    options.images = ImageStorage::Reference;
    ObjectExporter exporter;
    const auto first = exporter.toJson(*mesh, options);
    REQUIRE(first.find("data:image") == std::string::npos);

    ObjectLoader loader;
    auto loaded = loader.parse(first);
    REQUIRE(loaded != nullptr);
    const auto second = exporter.toJson(*loaded, options);

    CHECK(exporter.warnings().empty());
    CHECK(first == second);
}

TEST_CASE("An HDR environment keeps its floats through a save and a load") {

    // The exporter clamped a float texture to an 8-bit PNG, or referenced or
    // copied its .hdr, and the loader decoded every image to 8 bits while it
    // restored the float type beside them.
    const auto dir = std::filesystem::temp_directory_path() / "threepp-objectloader-hdr-test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "sky.hdr";
    {
        // Radiance RGBE, flat (a row under 8 pixels is never run-length coded):
        // each value is its byte times 2^(exponent - 136).
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n";
        const unsigned char rgbe[] = {
                128, 64, 32, 130, /**/ 200, 100, 50, 129,// top row in the file
                64, 128, 255, 131, /**/ 10, 20, 30, 136, // bottom row
        };
        out.write(reinterpret_cast<const char*>(rgbe), sizeof(rgbe));
    }

    auto environment = TextureLoader().load(file);
    REQUIRE(environment != nullptr);
    REQUIRE(environment->type == Type::Float);
    REQUIRE(environment->image().isFloat());
    const std::vector<float> original = environment->image().data<float>();
    REQUIRE(original.size() == 2 * 2 * 4);
    // The file's bottom row comes first, and its values are above 1: an 8-bit
    // copy clips them.
    CHECK(original[0] == 2.0f);
    CHECK(original[1] == 4.0f);
    CHECK(original[2] == 7.96875f);
    CHECK(original[12] == 1.5625f);

    auto scene = Scene::create();
    scene->environment = environment;

    const auto check = [&](const std::shared_ptr<Object3D>& loaded) {
        REQUIRE(loaded != nullptr);
        auto* back = loaded->as<Scene>();
        REQUIRE(back != nullptr);
        REQUIRE(back->environment != nullptr);
        CHECK(back->environment->type == Type::Float);
        REQUIRE(back->environment->image().isFloat());
        CHECK(back->environment->image().data<float>() == original);
    };

    SECTION("embedded") {
        ObjectExporter exporter;
        const auto text = exporter.toJson(*scene);
        CHECK(exporter.warnings().empty());

        ObjectLoader loader;
        auto loaded = loader.parse(text);
        check(loaded);
        CHECK(exporter.toJson(*loaded) == text);
    }

    SECTION("referenced") {
        ObjectExporterOptions options;
        options.images = ImageStorage::Reference;
        ObjectExporter exporter;
        const auto text = exporter.toJson(*scene, options);
        REQUIRE(text.find("data:") == std::string::npos);

        ObjectLoader loader;
        check(loader.parse(text));
    }

    SECTION("in an archive") {
        const auto path = dir / "sky.tpz";
        ObjectExporter exporter;
        exporter.save(*scene, path);

        ObjectLoader loader;
        check(loader.load(path));
    }
}

TEST_CASE("A float texture made in memory keeps its values through a save and a load") {

    // No file and no encoded bytes behind it, so the exporter has to encode the
    // pixels: as a PNG it clamped them to 8 bits, silently, and the load then
    // tagged those 8-bit pixels with the float type the document gave.
    const auto dir = std::filesystem::temp_directory_path() / "threepp-objectloader-float-test";
    std::filesystem::create_directories(dir);

    const auto roundTrip = [&](const std::shared_ptr<Texture>& texture, bool archive) {
        auto material = MeshStandardMaterial::create();
        material->map = texture;
        auto scene = Scene::create();
        scene->add(Mesh::create(BoxGeometry::create(), material));

        // and a save after the load writes what the first save did
        ObjectExporter exporter;
        ObjectLoader loader;
        std::shared_ptr<Object3D> loaded;
        if (archive) {
            const auto first = dir / "float.tpz";
            const auto second = dir / "float-again.tpz";
            exporter.save(*scene, first);
            CHECK(exporter.warnings().empty());
            loaded = loader.load(first);
            REQUIRE(loaded != nullptr);
            exporter.save(*loaded, second);
            CHECK(fileBytes(first) == fileBytes(second));
        } else {
            const auto first = exporter.toJson(*scene);
            CHECK(exporter.warnings().empty());
            loaded = loader.parse(first);
            REQUIRE(loaded != nullptr);
            CHECK(exporter.toJson(*loaded) == first);
        }
        std::shared_ptr<Texture> map;
        loaded->traverse([&](Object3D& o) {
            if (auto* m = o.materialAs<MeshStandardMaterial>(); m && m->map) map = m->map;
        });
        REQUIRE(map != nullptr);
        return map;
    };

    SECTION("four channels, embedded") {
        const std::vector<float> texels{0.25f, -1.5f, 2.f, 1.f, /**/ 1000.f, 0.125f, 3.75f, 0.5f};
        auto texture = DataTexture::create(texels, 2, 1);
        texture->type = Type::Float;

        auto back = roundTrip(texture, false);
        CHECK(back->type == Type::Float);
        REQUIRE(back->image().isFloat());
        CHECK(back->image().data<float>() == texels);
    }

    SECTION("three channels, in an archive") {
        const std::vector<float> texels{0.25f, -1.5f, 2.f, /**/ 1000.f, 0.125f, 3.75f};
        auto texture = DataTexture::create(texels, 1, 2);
        texture->type = Type::Float;
        texture->format = Format::RGB;

        auto back = roundTrip(texture, true);
        CHECK(back->type == Type::Float);
        CHECK(back->format == Format::RGB);
        REQUIRE(back->image().isFloat());
        CHECK(back->image().data<float>() == texels);
    }

    SECTION("half floats, embedded") {
        const std::vector<std::uint16_t> texels{0x3C00, 0x4000, 0xC200, 0x3800, /**/ 0x7BFF, 0x0001, 0x5640, 0x3C00};
        auto texture = DataTexture::create(texels, 2, 1);
        texture->type = Type::HalfFloat;

        auto back = roundTrip(texture, false);
        CHECK(back->type == Type::HalfFloat);
        REQUIRE(back->image().isHalfFloat());
        CHECK(back->image().data<std::uint16_t>() == texels);
    }
}

TEST_CASE("A document that tags an 8-bit image as float loads it as 8 bits") {

    // What a save of a float texture used to write: a PNG of its clamped pixels
    // under the float type. Uploading those bytes as floats reads past them.
    auto texture = DataTexture::create(std::vector<unsigned char>{10, 20, 30, 255}, 1, 1);
    auto material = MeshStandardMaterial::create();
    material->map = texture;
    auto mesh = Mesh::create(BoxGeometry::create(), material);

    auto text = ObjectExporter().toJson(*mesh);
    const std::string from = "\"type\":1009";
    const auto at = text.find(from);
    REQUIRE(at != std::string::npos);
    text.replace(at, from.size(), "\"type\":1015");

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    auto* parsedMaterial = parsed->materialAs<MeshStandardMaterial>();
    REQUIRE(parsedMaterial != nullptr);
    REQUIRE(parsedMaterial->map != nullptr);
    CHECK_FALSE(parsedMaterial->map->image().isFloat());
    CHECK(parsedMaterial->map->type == Type::UnsignedByte);
}

TEST_CASE("A compressed texture keeps its blocks and mip levels through an embedded save") {

    // Compressed blocks are not pixels: the exporter's PNG of them was either
    // nothing (DXT1 has less than a byte per pixel) or noise.
    const auto dir = std::filesystem::temp_directory_path() / "threepp-objectloader-dds-test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "blocks.dds";
    {
        // 8x8 DXT1 with two levels: four 8-byte blocks, then one.
        std::vector<unsigned char> dds(4 + 124 + 40, 0);
        const auto put32 = [&dds](size_t offset, std::uint32_t v) { std::memcpy(dds.data() + offset, &v, 4); };
        put32(0, 0x20534444u);// "DDS "
        put32(4, 124);
        put32(12, 8);
        put32(16, 8);
        put32(28, 2);
        put32(76, 32);
        put32(80, 0x00000004u);// DDPF_FOURCC
        put32(84, 0x31545844u);// "DXT1"
        for (size_t i = 0; i < 40; ++i) dds[128 + i] = static_cast<unsigned char>(i * 7 + 1);
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(dds.data()), static_cast<std::streamsize>(dds.size()));
    }

    auto texture = TextureLoader().load(file);
    REQUIRE(texture != nullptr);
    REQUIRE(texture->image().compressedFormat.has_value());
    REQUIRE(texture->mipmaps().size() == 1);

    auto material = MeshStandardMaterial::create();
    material->map = texture;
    auto mesh = Mesh::create(BoxGeometry::create(), material);

    ObjectExporter exporter;
    const auto text = exporter.toJson(*mesh);
    CHECK(exporter.warnings().empty());

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    auto* parsedMaterial = parsed->materialAs<MeshStandardMaterial>();
    REQUIRE(parsedMaterial != nullptr);
    REQUIRE(parsedMaterial->map != nullptr);
    const auto& back = *parsedMaterial->map;
    REQUIRE(back.images().size() == 1);
    CHECK(back.image().compressedFormat == texture->image().compressedFormat);
    CHECK(back.image().data<unsigned char>() == texture->image().data<unsigned char>());
    REQUIRE(back.mipmaps().size() == 1);
    CHECK(back.mipmaps().front().data<unsigned char>() == texture->mipmaps().front().data<unsigned char>());
}

TEST_CASE("Node placements save the same text after a load") {

    // A node is written as its position, quaternion and scale. Written as a
    // matrix it changed on a save after a load: the matrix composed from the
    // three decomposes to other floats (a scale of 0.99999994 after a quarter
    // turn), and to other signs for a mirrored scale.
    struct Case {
        const char* label;
        void (*apply)(Object3D&);
    };

    static constexpr float quarter = math::PI / 2;
    const auto floats = [](const Quaternion& q) {
        return std::array<float, 4>{static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)};
    };

    const Case cases[] = {
            {"no rotation", [](Object3D&) {}},
            {"quarter turn about x", [](Object3D& o) { o.rotation.x = quarter; }},
            {"quarter turn about y", [](Object3D& o) { o.rotation.y = quarter; }},
            {"quarter turn about z", [](Object3D& o) { o.rotation.z = quarter; }},
            {"minus a quarter turn about x", [](Object3D& o) { o.rotation.x = -quarter; }},
            {"quarter turns about x and y", [](Object3D& o) { o.rotation.set(quarter, quarter, 0); }},
            {"quarter turns about all three", [](Object3D& o) { o.rotation.set(quarter, quarter, quarter); }},
            {"half turn about x", [](Object3D& o) { o.rotation.x = math::PI; }},
            {"half turn about y", [](Object3D& o) { o.rotation.y = math::PI; }},
            {"half turn about z", [](Object3D& o) { o.rotation.z = math::PI; }},
            {"three quarters about y", [](Object3D& o) { o.rotation.y = 3 * quarter; }},
            {"quaternion (1,0,0,0)", [](Object3D& o) { o.quaternion.set(1, 0, 0, 0); }},
            {"quaternion (0,1,0,0)", [](Object3D& o) { o.quaternion.set(0, 1, 0, 0); }},
            {"quaternion (0,0,1,0)", [](Object3D& o) { o.quaternion.set(0, 0, 1, 0); }},
            {"euler (0.3, 1.1, -2.0)", [](Object3D& o) { o.rotation.set(0.3f, 1.1f, -2.0f); }},
            {"euler (-2.9, 0.01, 3.1)", [](Object3D& o) { o.rotation.set(-2.9f, 0.01f, 3.1f); }},
            {"euler y = 0.5", [](Object3D& o) { o.rotation.y = 0.5f; }},
            {"euler (1.2, -0.7, 0.4) in order ZYX", [](Object3D& o) { o.rotation.set(1.2f, -0.7f, 0.4f, Euler::ZYX); }},
            {"axis angle", [](Object3D& o) { o.quaternion.setFromAxisAngle(Vector3(1, 2, 3).normalize(), 1.234f); }},
            {"a quaternion that is not of unit length", [](Object3D& o) { o.quaternion.set(0.2f, 0.4f, 0.1f, 0.7f); }},
            {"non-uniform scale", [](Object3D& o) { o.scale.set(2.f, 0.5f, 3.f); }},
            {"non-uniform scale, rotated", [](Object3D& o) {
                 o.rotation.set(0.3f, 1.1f, -2.0f);
                 o.scale.set(0.1f, 7.3f, 1.7f);
             }},
            {"non-uniform scale after a quarter turn", [](Object3D& o) {
                 o.rotation.x = quarter;
                 o.scale.set(3.f, 1.f, 0.25f);
             }},
            {"mirrored in x", [](Object3D& o) { o.scale.set(-1.f, 1.f, 1.f); }},
            {"mirrored in y, rotated", [](Object3D& o) {
                 o.rotation.set(0.3f, 1.1f, -2.0f);
                 o.scale.set(1.f, -2.f, 3.f);
             }},
            {"mirrored in z after a quarter turn", [](Object3D& o) {
                 o.rotation.y = quarter;
                 o.scale.set(1.5f, 1.5f, -1.5f);
             }},
            {"two axes negative", [](Object3D& o) { o.scale.set(-2.f, -0.5f, 1.f); }},
            {"all three axes negative", [](Object3D& o) {
                 o.rotation.z = 0.8f;
                 o.scale.set(-1.f, -1.f, -1.f);
             }},
            {"a zero scale", [](Object3D& o) {
                 o.rotation.y = 0.5f;
                 o.scale.set(1.f, 0.f, 1.f);
             }},
    };

    for (const auto& c : cases) {

        INFO(c.label);

        // the case on a node, on a parent and on that parent's child
        auto scene = Scene::create();
        auto node = Group::create();
        node->name = "node";
        node->position.set(1.25f, -2.f, 3.1f);
        c.apply(*node);
        scene->add(node);

        auto parent = Group::create();
        parent->name = "parent";
        c.apply(*parent);
        auto child = Mesh::create(BoxGeometry::create(), MeshBasicMaterial::create());
        child->name = "child";
        child->position.set(0.1f, 0.2f, 0.3f);
        c.apply(*child);
        parent->add(child);
        scene->add(parent);

        const Vector3 position = node->position;
        const auto quaternion = floats(node->quaternion);
        const Vector3 scale = node->scale;

        ObjectExporter exporter;
        const auto first = exporter.toJson(*scene);

        // the export leaves the node as it was
        CHECK((node->position.x == position.x && node->position.y == position.y && node->position.z == position.z));
        CHECK(floats(node->quaternion) == quaternion);
        CHECK((node->scale.x == scale.x && node->scale.y == scale.y && node->scale.z == scale.z));

        ObjectLoader loader;
        auto loaded = loader.parse(first);
        REQUIRE(loaded != nullptr);
        const auto second = exporter.toJson(*loaded);

        auto reloaded = loader.parse(second);
        REQUIRE(reloaded != nullptr);
        const auto third = exporter.toJson(*reloaded);

        CHECK(first == second);
        CHECK(second == third);

        // the loaded node has the very floats of the one that was saved
        auto* back = loaded->getObjectByName("node");
        REQUIRE(back != nullptr);
        CHECK((back->position.x == position.x && back->position.y == position.y && back->position.z == position.z));
        CHECK(floats(back->quaternion) == quaternion);
        CHECK((back->scale.x == scale.x && back->scale.y == scale.y && back->scale.z == scale.z));

        // and its matrix is the one composed from them, without a render
        Matrix4 composed;
        composed.compose(node->position, node->quaternion, node->scale);
        CHECK(back->matrix->elements == composed.elements);
    }
}

TEST_CASE("A node is written as position, quaternion and scale; one with its own matrix as the matrix") {

    auto scene = Scene::create();

    auto placed = Group::create();
    placed->name = "placed";
    placed->position.set(1, 2, 3);
    placed->rotation.x = math::PI / 2;
    placed->scale.set(2, 2, 2);
    scene->add(placed);

    // matrixAutoUpdate off: the matrix is the node's placement, here with a shear no
    // position, quaternion and scale can express
    auto sheared = Group::create();
    sheared->name = "sheared";
    sheared->matrixAutoUpdate = false;
    sheared->matrix->set(1, 0.5f, 0, 4,
                         0, 1, 0, 5,
                         0, 0.25f, 1, 6,
                         0, 0, 0, 1);
    scene->add(sheared);

    ObjectExporter exporter;
    const auto first = exporter.toJson(*scene);
    const auto doc = nlohmann::json::parse(first);

    const nlohmann::json* placedJson = nullptr;
    const nlohmann::json* shearedJson = nullptr;
    for (const auto& child : doc["object"]["children"]) {
        if (child.value("name", "") == "placed") placedJson = &child;
        if (child.value("name", "") == "sheared") shearedJson = &child;
    }
    REQUIRE(placedJson != nullptr);
    REQUIRE(shearedJson != nullptr);

    CHECK_FALSE(placedJson->contains("matrix"));
    CHECK_FALSE(placedJson->contains("matrixAutoUpdate"));
    CHECK((*placedJson)["position"] == nlohmann::json::array({1.f, 2.f, 3.f}));
    CHECK((*placedJson)["scale"] == nlohmann::json::array({2.f, 2.f, 2.f}));
    REQUIRE((*placedJson)["quaternion"].size() == 4);
    CHECK((*placedJson)["quaternion"][0].get<float>() == static_cast<float>(placed->quaternion.x));// x, y, z, w
    CHECK((*placedJson)["quaternion"][3].get<float>() == static_cast<float>(placed->quaternion.w));

    CHECK(shearedJson->contains("matrix"));
    CHECK((*shearedJson)["matrixAutoUpdate"] == false);
    CHECK_FALSE(shearedJson->contains("position"));
    CHECK_FALSE(shearedJson->contains("quaternion"));
    CHECK_FALSE(shearedJson->contains("scale"));

    ObjectLoader loader;
    auto loaded = loader.parse(first);
    REQUIRE(loaded != nullptr);
    auto* back = loaded->getObjectByName("sheared");
    REQUIRE(back != nullptr);
    CHECK_FALSE(back->matrixAutoUpdate);
    CHECK(back->matrix->elements == sheared->matrix->elements);

    const auto second = exporter.toJson(*loaded);
    CHECK(first == second);
}

TEST_CASE("A document that places its nodes by matrix loads, and is stable from its first save on") {

    // the form ObjectExporter wrote before, and the one three.js' Object3D.toJSON writes:
    // a quarter turn about x, scaled by 2, at (1, 2, 3)
    const char* text = R"({
        "metadata": {"version": 4.5, "type": "Object", "generator": "Object3D.toJSON"},
        "object": {
            "uuid": "00000000-0000-0000-0000-000000000001", "type": "Scene", "name": "scene",
            "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
            "children": [
                { "uuid": "00000000-0000-0000-0000-000000000002", "type": "Group", "name": "turned",
                  "matrix": [2,0,0,0, 0,0,2,0, 0,-2,0,0, 1,2,3,1] },
                { "uuid": "00000000-0000-0000-0000-000000000003", "type": "Group", "name": "fixed",
                  "matrixAutoUpdate": false,
                  "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 7,8,9,1] }
            ]
        }
    })";

    ObjectLoader loader;
    auto loaded = loader.parse(text);
    REQUIRE(loaded != nullptr);

    auto* turned = loaded->getObjectByName("turned");
    REQUIRE(turned != nullptr);
    CHECK(turned->matrixAutoUpdate);
    CHECK_THAT(turned->position.x, WithinAbs(1.0, 1e-6));
    CHECK_THAT(turned->position.y, WithinAbs(2.0, 1e-6));
    CHECK_THAT(turned->position.z, WithinAbs(3.0, 1e-6));
    CHECK_THAT(turned->scale.x, WithinAbs(2.0, 1e-5));
    CHECK_THAT(turned->scale.y, WithinAbs(2.0, 1e-5));
    CHECK_THAT(turned->scale.z, WithinAbs(2.0, 1e-5));
    CHECK_THAT(static_cast<float>(turned->rotation.x), WithinAbs(math::PI / 2, 1e-5));

    auto* fixed = loaded->getObjectByName("fixed");
    REQUIRE(fixed != nullptr);
    CHECK_FALSE(fixed->matrixAutoUpdate);
    CHECK(fixed->matrix->elements[12] == 7.f);

    // its first save is in the new form (the one-time difference); every save after it is the same text
    ObjectExporter exporter;
    const auto first = exporter.toJson(*loaded);
    CHECK(first.find("\"quaternion\"") != std::string::npos);

    auto again = loader.parse(first);
    REQUIRE(again != nullptr);
    const auto second = exporter.toJson(*again);
    auto oncemore = loader.parse(second);
    REQUIRE(oncemore != nullptr);
    const auto third = exporter.toJson(*oncemore);
    CHECK(first == second);
    CHECK(second == third);
}

TEST_CASE("position, rotation, quaternion and scale are read as three.js reads them") {

    // without a matrix three.js' ObjectLoader reads the four keys, each on its own and in
    // this order, so a quaternion has the last word over a rotation
    const char* text = R"({
        "metadata": {"version": 4.5, "type": "Object"},
        "object": {
            "uuid": "00000000-0000-0000-0000-000000000001", "type": "Scene", "name": "scene",
            "children": [
                { "uuid": "00000000-0000-0000-0000-000000000002", "type": "Group", "name": "moved",
                  "position": [1, 2, 3] },
                { "uuid": "00000000-0000-0000-0000-000000000003", "type": "Group", "name": "euler",
                  "rotation": [0.5, 0, 0, "XYZ"], "scale": [1, -2, 3] },
                { "uuid": "00000000-0000-0000-0000-000000000004", "type": "Group", "name": "both",
                  "rotation": [0.5, 0, 0], "quaternion": [0, 1, 0, 0] },
                { "uuid": "00000000-0000-0000-0000-000000000005", "type": "Group", "name": "none" }
            ]
        }
    })";

    ObjectLoader loader;
    auto loaded = loader.parse(text);
    REQUIRE(loaded != nullptr);

    auto* moved = loaded->getObjectByName("moved");
    REQUIRE(moved != nullptr);
    CHECK((moved->position.x == 1.f && moved->position.y == 2.f && moved->position.z == 3.f));
    CHECK((static_cast<float>(moved->quaternion.x) == 0.f && static_cast<float>(moved->quaternion.w) == 1.f));
    CHECK((moved->scale.x == 1.f && moved->scale.y == 1.f && moved->scale.z == 1.f));
    CHECK(moved->matrix->elements[12] == 1.f);
    CHECK(moved->matrix->elements[13] == 2.f);
    CHECK(moved->matrix->elements[14] == 3.f);

    auto* euler = loaded->getObjectByName("euler");
    REQUIRE(euler != nullptr);
    CHECK(static_cast<float>(euler->rotation.x) == 0.5f);
    CHECK_THAT(static_cast<float>(euler->quaternion.x), WithinAbs(std::sin(0.25), 1e-6));
    CHECK_THAT(static_cast<float>(euler->quaternion.w), WithinAbs(std::cos(0.25), 1e-6));
    CHECK((euler->scale.x == 1.f && euler->scale.y == -2.f && euler->scale.z == 3.f));

    auto* both = loaded->getObjectByName("both");
    REQUIRE(both != nullptr);
    const std::array<float, 4> y180{static_cast<float>(both->quaternion.x), static_cast<float>(both->quaternion.y),
                                    static_cast<float>(both->quaternion.z), static_cast<float>(both->quaternion.w)};
    CHECK(y180 == std::array<float, 4>{0.f, 1.f, 0.f, 0.f});

    auto* none = loaded->getObjectByName("none");
    REQUIRE(none != nullptr);
    CHECK((none->position.x == 0.f && static_cast<float>(none->quaternion.w) == 1.f && none->scale.x == 1.f));
}

TEST_CASE("directional and spot light targets survive the round-trip") {

    auto scene = Scene::create();

    // The target comes after its light: it is found whatever the order.
    auto sun = DirectionalLight::create();
    sun->name = "sun";
    auto aim = Object3D::create();
    aim->name = "aim";
    aim->position.set(5.f, 0.f, -2.f);
    sun->setTarget(*aim);
    scene->add(sun);
    scene->add(aim);

    // A spot aimed at its own child, as the glTF loader aims a light.
    auto spot = SpotLight::create();
    spot->name = "spot";
    auto child = Object3D::create();
    child->name = "child";
    child->position.set(0.f, 0.f, -1.f);
    spot->add(child);
    spot->setTarget(*child);
    scene->add(spot);

    auto plain = DirectionalLight::create();
    plain->name = "plain";
    scene->add(plain);

    ObjectExporter exporter;
    auto document = nlohmann::json::parse(exporter.toJson(*scene));

    // three.js's key, and only on a light that was aimed.
    int aimed = 0;
    for (auto& entry : document["object"]["children"]) {
        const auto name = entry.value("name", "");
        if (name == "sun") CHECK(entry.value("target", "") == aim->uuid);
        if (name == "spot") CHECK(entry.value("target", "") == child->uuid);
        if (name == "plain") CHECK_FALSE(entry.contains("target"));
        if (entry.contains("target")) ++aimed;
    }
    CHECK(aimed == 2);

    ObjectLoader loader;
    auto loaded = loader.parse(document.dump());
    REQUIRE(loaded);

    auto* loadedSun = dynamic_cast<DirectionalLight*>(loaded->getObjectByName("sun"));
    auto* loadedSpot = dynamic_cast<SpotLight*>(loaded->getObjectByName("spot"));
    auto* loadedPlain = dynamic_cast<DirectionalLight*>(loaded->getObjectByName("plain"));
    REQUIRE(loadedSun);
    REQUIRE(loadedSpot);
    REQUIRE(loadedPlain);
    CHECK(&loadedSun->target() == loaded->getObjectByName("aim"));
    CHECK(&loadedSpot->target() == loaded->getObjectByName("child"));
    CHECK(loadedPlain->target().parent == nullptr);

    // three.js writes the uuid of a target that was never added to the scene.
    for (auto& entry : document["object"]["children"]) {
        if (entry.value("name", "") == "sun") entry["target"] = "00000000-0000-0000-0000-000000000000";
    }
    auto dangling = loader.parse(document.dump());
    REQUIRE(dangling);
    auto* unaimed = dynamic_cast<DirectionalLight*>(dangling->getObjectByName("sun"));
    REQUIRE(unaimed);
    CHECK(unaimed->target().parent == nullptr);
}

namespace {

    const std::string kIdentityMatrix = "[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]";

    // A one-node document whose uuid is whatever JSON text `uuid` is.
    std::string groupDocument(const std::string& uuid, const std::string& images = "") {

        return R"({"metadata":{"version":4.5,"type":"Object"},)" + images +
               R"("object":{"uuid":)" + uuid + R"(,"type":"Group","layers":1,"matrix":)" + kIdentityMatrix + "}}";
    }

}// namespace

TEST_CASE("A document with a field of the wrong type is reported and not thrown") {

    ObjectLoader loader;

    // A number where the uuid string belongs: nlohmann's type error used to
    // leave parse() for a caller whose API otherwise answers nullptr + warnings().
    std::shared_ptr<Object3D> parsed;
    REQUIRE_NOTHROW(parsed = loader.parse(groupDocument("12345")));
    CHECK(parsed == nullptr);
    REQUIRE_FALSE(loader.warnings().empty());

    // the same loader still reads a good document, and its warnings are its own
    REQUIRE_NOTHROW(parsed = loader.parse(groupDocument(R"("GOOD")")));
    REQUIRE(parsed != nullptr);
    CHECK(parsed->uuid == "GOOD");
    CHECK(loader.warnings().empty());
}

TEST_CASE("load() leaves the loader as it found it when a document cannot be read") {

    // load() points the loader at the document's own directory, and at the archive
    // it opened, for the length of the call. A document whose parse threw skipped
    // the lines that put them back, and the next document's relative image urls
    // were read from that directory, or from that archive.
    const auto dir = std::filesystem::temp_directory_path() / "threepp_objectloader_restore";
    std::filesystem::create_directories(dir);
    const struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{dir};
    const auto png = loadertest::writeTinyPng("threepp_objectloader_restore/threepp_restore_picture.png");

    ObjectLoader loader;
    std::shared_ptr<Object3D> loaded;

    // A document naming a picture, and the warning a picture that is not found gets.
    const auto namingPicture = [&](const std::string& url) {
        loaded = loader.parse(groupDocument(R"("PICTURE")", R"("images":[{"uuid":"IMG","url":")" + url + R"("}],)"));
        REQUIRE(loaded != nullptr);
        REQUIRE(loader.warnings().size() == 1);
        CHECK(loader.warnings().front().find("could not decode image 'IMG'") != std::string::npos);
    };

    SECTION("a document beside a picture") {
        const auto bad = dir / "bad.json";
        {
            std::ofstream out(bad, std::ios::binary | std::ios::trunc);
            out << groupDocument("12345");
        }
        REQUIRE_NOTHROW(loaded = loader.load(bad));
        CHECK(loaded == nullptr);
        CHECK_FALSE(loader.warnings().empty());

        // The picture sits beside the bad document, not in the working directory.
        namingPicture("threepp_restore_picture.png");
    }

    SECTION("an archive holding a picture") {
        std::vector<unsigned char> pngBytes;
        {
            std::ifstream in(png, std::ios::binary);
            pngBytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        REQUIRE_FALSE(pngBytes.empty());

        ZipWriter zip;
        zip.add("scene.json", groupDocument("12345"));
        zip.add("images/threepp_restore_picture.png", pngBytes);
        const auto bad = dir / "bad.tpz";
        zip.writeTo(bad);

        REQUIRE_NOTHROW(loaded = loader.load(bad));
        CHECK(loaded == nullptr);
        CHECK_FALSE(loader.warnings().empty());

        // The picture is in the archive that was opened, and not anywhere the next document looks.
        namingPicture("images/threepp_restore_picture.png");
    }
}

TEST_CASE("A parsed skeleton keeps its bones alive") {

    // The bones sit under an armature of their own, beside the mesh. A caller who
    // keeps the SkinnedMesh and lets the document root go takes the armature with
    // it, and the skeleton used to hold the bones without owning them.
    auto root = Group::create();
    auto armature = Group::create();
    armature->name = "armature";
    auto boneA = Bone::create();
    boneA->name = "boneA";
    auto boneB = Bone::create();
    boneB->name = "boneB";
    boneB->position.set(0, 1, 0);
    boneA->add(boneB);
    armature->add(boneA);
    root->add(armature);

    auto skinned = SkinnedMesh::create(makeDataGeometry(), MeshStandardMaterial::create());
    skinned->name = "skinned";
    root->add(skinned);
    skinned->bind(Skeleton::create({boneA, boneB}));

    const auto text = ObjectExporter().toJson(*root);

    ObjectLoader loader;
    auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    auto* parsedSkinned = dynamic_cast<SkinnedMesh*>(parsed->getObjectByName("skinned"));
    REQUIRE(parsedSkinned != nullptr);
    REQUIRE(parsedSkinned->skeleton != nullptr);
    REQUIRE(parsedSkinned->skeleton->bones.size() == 2);

    const std::shared_ptr<Object3D> keptMesh = parsedSkinned->shared_from_this();
    const std::weak_ptr<Object3D> firstBone = parsedSkinned->skeleton->bones[0]->weak_from_this();
    const std::weak_ptr<Object3D> secondBone = parsedSkinned->skeleton->bones[1]->weak_from_this();

    parsed.reset();// the root, and the armature with it

    CHECK_FALSE(firstBone.expired());
    CHECK_FALSE(secondBone.expired());
    if (const auto bone = firstBone.lock()) CHECK(bone->name == "boneA");
}

TEST_CASE("a stand of trees comes back planted as it was, and goes on changing level") {

    using namespace threepp::vegetation;
    const auto near = BoxGeometry::create(1.f, 4.f, 1.f), far = BoxGeometry::create(2.f, 4.f, 2.f);
    const auto bark = MeshStandardMaterial::create(), leaves = MeshStandardMaterial::create();
    const auto scene = Scene::create();
    const auto stand = makeStand({{near, near, bark, leaves, 0.f}, {far, nullptr, bark, nullptr, 30.f}},
                                 {Matrix4(), Matrix4().makeTranslation(70.f, 1.f, 3.f)}, 10.f, {0.f, 2.f, 0.f}, {Color(1.f, 0.5f, 0.25f), Color(0.125f, 1.f, 1.f)});
    stand->traverseType<InstancedMesh>([](InstancedMesh& mesh) { mesh.receiveShadow = false; });
    scene->add(stand);

    ObjectLoader loader;
    const auto parsed = loader.parse(ObjectExporter().toJson(*scene));
    REQUIRE(parsed != nullptr);
    Stand* back = nullptr;
    parsed->traverseType<Stand>([&](Stand& s) { back = &s; });
    REQUIRE(back != nullptr);
    CHECK(back->children.size() == 1);
    CHECK(back->cellSize() == 10.f);
    CHECK(back->middle() == stand->middle());
    REQUIRE(back->places().size() == 2);
    CHECK(back->places()[1].elements == stand->places()[1].elements);
    CHECK(back->colors() == stand->colors());
    REQUIRE(back->forms().size() == 2);
    CHECK(back->forms()[1].distance == 30.f);
    CHECK(back->forms()[1].foliage == nullptr);
    CHECK(back->forms()[0].trunkMaterial == back->forms()[1].trunkMaterial);
    int meshes = 0;
    back->traverseType<InstancedMesh>([&](InstancedMesh& mesh) {
        ++meshes;
        CHECK_FALSE(mesh.receiveShadow);
    });
    CHECK(meshes == 3);

    PerspectiveCamera camera;
    camera.position.z = 5.f;
    parsed->updateMatrixWorld(true);
    camera.updateMatrixWorld();
    back->update(camera);
    CHECK(back->field()->drawn(0) == 1);
    CHECK(back->field()->drawn(1) == 1);
}

TEST_CASE("a LOD written by three.js keeps its hysteresis") {

    // The shape of three.js's Object3D.toJSON() for a LOD with two levels.
    const std::string text = R"({
        "metadata": {"version": 4.6, "type": "Object"},
        "object": {
            "uuid": "11111111-1111-1111-1111-111111111111", "type": "LOD", "autoUpdate": true,
            "levels": [
                {"object": "22222222-2222-2222-2222-222222222222", "distance": 0, "hysteresis": 0},
                {"object": "33333333-3333-3333-3333-333333333333", "distance": 25, "hysteresis": 0.1}
            ],
            "children": [
                {"uuid": "22222222-2222-2222-2222-222222222222", "type": "Group"},
                {"uuid": "33333333-3333-3333-3333-333333333333", "type": "Group"}
            ]
        }
    })";

    ObjectLoader loader;
    const auto parsed = loader.parse(text);
    REQUIRE(parsed != nullptr);
    const auto* lod = parsed->as<LOD>();
    REQUIRE(lod != nullptr);
    REQUIRE(lod->getLevels().size() == 2);
    CHECK_THAT(lod->getLevels()[1].distance, WithinAbs(25.f, 1e-6));
    CHECK_THAT(lod->getLevels()[1].hysteresis, WithinAbs(0.1f, 1e-6));
}
