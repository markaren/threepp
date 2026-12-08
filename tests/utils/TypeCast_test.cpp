// utils::typeCast keeps, per class, where a T sits in an object. It has to answer as dynamic_cast does, for the first
// object of a class and for every later one, however the classes alternate: this holds the compiler's layout to it.

#include <catch2/catch_test_macros.hpp>

#include "threepp/utils/TypeCast.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/InstancedBufferGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/materials/materials.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"

#include <memory>
#include <thread>
#include <vector>

using namespace threepp;
using utils::typeCast;

namespace {

    // every object against every T, the list twice over: the classes alternate, and each class has two objects
    template<class T, class B>
    int mismatches(const std::vector<std::shared_ptr<B>>& objects) {
        int bad = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& o : objects) {
                B* p = o.get();
                bad += typeCast<T>(p) != dynamic_cast<T*>(p);
                bad += typeCast<T>(p) != dynamic_cast<T*>(p);// again, now from what was kept
                const B* c = p;
                bad += typeCast<T>(c) != dynamic_cast<const T*>(c);
            }
        }
        return bad;
    }

    template<class... T, class B>
    int mismatchesOf(const std::vector<std::shared_ptr<B>>& objects) {
        return (mismatches<T>(objects) + ...);
    }

    std::vector<std::shared_ptr<Material>> someMaterials() {
        std::vector<std::shared_ptr<Material>> m;
        for (int i = 0; i < 2; ++i) {
            m.push_back(MeshBasicMaterial::create());
            m.push_back(MeshStandardMaterial::create());
            m.push_back(MeshPhysicalMaterial::create());
            m.push_back(MeshLambertMaterial::create());
            m.push_back(MeshPhongMaterial::create());
            m.push_back(MeshToonMaterial::create());
            m.push_back(MeshNormalMaterial::create());
            m.push_back(MeshMatcapMaterial::create());
            m.push_back(MeshDepthMaterial::create());
            m.push_back(LineBasicMaterial::create());
            m.push_back(LineDashedMaterial::create());
            m.push_back(PointsMaterial::create());
            m.push_back(SpriteMaterial::create());
            m.push_back(ShaderMaterial::create());
            m.push_back(RawShaderMaterial::create());
            m.push_back(ShadowMaterial::create());
        }
        return m;
    }

    std::vector<std::shared_ptr<Object3D>> someObjects() {
        std::vector<std::shared_ptr<Object3D>> o;
        for (int i = 0; i < 2; ++i) {
            o.push_back(Object3D::create());
            o.push_back(Mesh::create());
            o.push_back(InstancedMesh::create(BufferGeometry::create(), MeshBasicMaterial::create(), 2));
            o.push_back(SkinnedMesh::create(BufferGeometry::create(), MeshBasicMaterial::create()));
            o.push_back(Group::create());
            o.push_back(LOD::create());
            o.push_back(Sprite::create());
            o.push_back(Points::create());
            o.push_back(Line::create());
            o.push_back(LineSegments::create());
            o.push_back(LineLoop::create());
            o.push_back(Scene::create());
            o.push_back(DirectionalLight::create());
            o.push_back(PointLight::create());
            o.push_back(PerspectiveCamera::create());
        }
        return o;
    }

}// namespace

TEST_CASE("typeCast answers as dynamic_cast for materials") {

    const auto materials = someMaterials();

    CHECK(mismatchesOf<MaterialWithColor, MaterialWithMap, MaterialWithSpecularMap, MaterialWithDisplacementMap,
                       MaterialWithNormalMap, MaterialWithBumpMap, MaterialWithRoughness, MaterialWithMetalness,
                       MaterialWithAlphaMap, MaterialWithEmissive, MaterialWithAoMap, MaterialWithLightMap,
                       MaterialWithReflectivity, MaterialWithWireframe, MaterialWithEnvMap, MaterialWithTransmission,
                       MaterialWithMorphTargets, MaterialWithLineWidth>(materials) == 0);
    CHECK(mismatchesOf<ShaderMaterial, RawShaderMaterial, SpriteMaterial, MeshStandardMaterial, MeshPhysicalMaterial,
                       MeshLambertMaterial, MeshPhongMaterial, MeshToonMaterial, MeshMatcapMaterial, MeshDepthMaterial,
                       MeshNormalMaterial, LineBasicMaterial, LineDashedMaterial, PointsMaterial, ShadowMaterial>(materials) == 0);
}

TEST_CASE("typeCast answers as dynamic_cast for objects") {

    const auto objects = someObjects();

    CHECK(mismatchesOf<Mesh, InstancedMesh, SkinnedMesh, ObjectWithMaterials, Group, LOD, Sprite, Points, Line,
                       LineSegments, LineLoop, Scene, Light, DirectionalLight, Camera>(objects) == 0);

    // and the pointer it gives is usable
    const auto mesh = Mesh::create(BufferGeometry::create(), MeshStandardMaterial::create());
    Object3D* o = mesh.get();
    REQUIRE(typeCast<ObjectWithMaterials>(o) != nullptr);
    CHECK(typeCast<ObjectWithMaterials>(o)->materials().front() == mesh->material());
}

TEST_CASE("typeCast takes null, geometries, and another thread") {

    CHECK(typeCast<Mesh>(static_cast<Object3D*>(nullptr)) == nullptr);

    std::vector<std::shared_ptr<BufferGeometry>> geometries{BufferGeometry::create(), std::make_shared<InstancedBufferGeometry>(),
                                                            BufferGeometry::create(), std::make_shared<InstancedBufferGeometry>()};
    CHECK(mismatches<InstancedBufferGeometry>(geometries) == 0);

    const auto materials = someMaterials();
    int bad = -1;
    std::thread([&] { bad = mismatchesOf<MaterialWithEnvMap, MaterialWithWireframe, SpriteMaterial>(materials); }).join();
    CHECK(bad == 0);
}
