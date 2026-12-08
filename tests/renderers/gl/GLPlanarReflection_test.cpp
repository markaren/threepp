// PlanarReflection's far limit leaves out of the mirror pass what lies wholly beyond it, going by the
// object's bounding sphere. An instanced mesh's sphere is not its geometry's: it covers every instance,
// and the mesh's own origin says nothing about where they are. An object that opted out of frustum
// culling has said its bounds cannot be trusted, and the far limit is a cull too.

#include "gl_test_helpers.hpp"

#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/PlanarReflection.hpp"

#include <stdexcept>

using namespace gltest;

namespace {

    // The camera looks down on the water plane from a few metres; the far limit is 50 m.
    struct Mirror {

        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<PerspectiveCamera> camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
        PlanarReflection reflection;
        GLRenderer renderer{glCanvas()};

        Mirror() {
            camera->position.set(0, 2, 5);
            camera->lookAt(Vector3{0, 0, 0});
            reflection.options.farDistance = 50.f;
        }

        // How many objects the far limit left out of one mirror pass.
        size_t culled() {
            // The far limit goes by the world matrices as they are.
            scene->updateMatrixWorld(true);
            REQUIRE(reflection.render(renderer, *scene, *camera));
            return reflection.culledByFar();
        }
    };

    std::shared_ptr<Mesh> boxAt(float z) {
        auto box = Mesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create());
        box->position.set(0, 0, z);
        return box;
    }

}// namespace

TEST_CASE("PlanarReflection: a mesh wholly beyond the far limit is left out of the mirror", "[reflection]") {

    Mirror mirror;
    mirror.scene->add(boxAt(-500.f));
    mirror.scene->add(boxAt(-10.f));

    CHECK(mirror.culled() == 1);
}

TEST_CASE("PlanarReflection: a mesh that is not frustum culled is never left out", "[reflection]") {

    Mirror mirror;
    auto far = boxAt(-500.f);
    far->frustumCulled = false;
    mirror.scene->add(far);

    CHECK(mirror.culled() == 0);
}

TEST_CASE("PlanarReflection: a pass without a far limit leaves what an earlier pass left out alone", "[reflection]") {

    Mirror mirror;
    auto far = boxAt(-500.f);
    mirror.scene->add(far);
    REQUIRE(mirror.culled() == 1);

    // Its owner hides it after that pass. A pass with no far limit must not show it
    // again: the object it would have touched may as well be gone by then.
    far->visible = false;
    mirror.reflection.options.farDistance = 0.f;
    CHECK(mirror.culled() == 0);
    CHECK_FALSE(far->visible);
}

TEST_CASE("PlanarReflection: an instanced mesh is judged by where its instances are", "[reflection]") {

    // The mesh's own origin is 200 m away; its one instance is moved back to the middle of the scene.
    auto instanced = InstancedMesh::create(BoxGeometry::create(1, 1, 1), MeshBasicMaterial::create(), 1);
    instanced->position.set(0, 0, -200.f);
    Matrix4 back;
    back.makeTranslation(0, 0, 200.f);
    instanced->setMatrixAt(0, back);

    Mirror mirror;
    mirror.scene->add(instanced);

    SECTION("the instance is near: it stays") {
        CHECK(mirror.culled() == 0);
    }

    SECTION("the instance is far too: it goes") {
        Matrix4 further;
        further.makeTranslation(0, 0, -300.f);
        instanced->setMatrixAt(0, further);
        CHECK(mirror.culled() == 1);
    }
}

TEST_CASE("PlanarReflection: a throw from inside its render puts back what it set aside", "[reflection]") {

    Mirror mirror;
    auto water = boxAt(0.f);// the mesh that reads the mirror, hidden from it
    mirror.reflection.hidden.push_back(water.get());
    mirror.scene->add(water);
    auto far = boxAt(-500.f);// left out by the far limit
    mirror.scene->add(far);
    mirror.scene->background = Color(0x336699);

    auto failing = boxAt(-10.f);
    bool armed = true;
    failing->onBeforeRender = RenderCallback([&](void*, Object3D*, Camera*, BufferGeometry*, Material*, std::optional<GeometryGroup>) {
        if (armed) {
            armed = false;
            throw std::runtime_error("onBeforeRender failed");
        }
    });
    mirror.scene->add(failing);

    mirror.renderer.setClearColor(Color(0x204060), 0.5f);
    mirror.scene->updateMatrixWorld(true);
    CHECK_THROWS(mirror.reflection.render(mirror.renderer, *mirror.scene, *mirror.camera));
    CHECK_FALSE(armed);

    CHECK(water->visible);
    CHECK(far->visible);
    CHECK(mirror.scene->background.isColor());
    CHECK(mirror.renderer.getRenderTarget() == nullptr);
    CHECK(mirror.renderer.shadowMap().autoUpdate);
    Color clearColor;
    mirror.renderer.getClearColor(clearColor);
    CHECK(clearColor.equals(Color(0x204060)));
    CHECK(mirror.renderer.getClearAlpha() == 0.5f);

    // The next pass runs whole.
    CHECK(mirror.culled() == 1);
    CHECK(water->visible);
    CHECK(far->visible);
}
