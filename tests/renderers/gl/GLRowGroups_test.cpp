// InstancedMesh::rowGroups on GLRenderer: the rows in the groups that reach into a view are drawn, each with what is its own,
// and no other; and a shadow map is a view of its own.

#include "gl_test_helpers.hpp"

#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <array>

using namespace gltest;

namespace {

    using RowGroup = InstancedMesh::RowGroup;

    // Eight strips side by side, each with a colour and a fade of its own; those that are not to be seen are scaled to nothing.
    std::shared_ptr<InstancedMesh> strips(const std::array<bool, 8>& there) {

        auto mesh = InstancedMesh::create(PlaneGeometry::create(0.25f, 2), MeshBasicMaterial::create(), 8);
        for (int i = 0; i < 8; ++i) {
            const auto u = static_cast<unsigned int>(i);
            Matrix4 at;
            if (!there[u]) at.makeScale(0.f, 0.f, 0.f);
            mesh->setMatrixAt(u, at.setPosition(-0.875f + 0.25f * static_cast<float>(i), 0, 0));
            mesh->setColorAt(u, Color(0.2f + 0.1f * static_cast<float>(i), 1.f - 0.1f * static_cast<float>(i), 0.5f));
            mesh->setFadeAt(u, i % 3 == 2 ? 0.5f : 1.f);
        }
        return mesh;
    }

    RowGroup group(std::uint32_t first, std::uint32_t count) {

        return {first, count, Sphere({-0.875f + 0.25f * (static_cast<float>(first) + 0.5f * static_cast<float>(count - 1)), 0, 0}, 1.2f)};
    }

}// namespace

TEST_CASE("the rows in groups are drawn, with their own colours and fades, and no others") {

    GLRenderer renderer(glCanvas());
    OrthographicCamera camera{-1, 1, 1, -1, 0.1f, 10};
    camera.position.z = 1;
    const auto picture = [&](const std::shared_ptr<InstancedMesh>& mesh) {
        auto scene = Scene::create();
        scene->background = Color(0, 0, 0);
        scene->add(mesh);
        renderer.render(*scene, camera);
        return renderer.readRGBPixels();
    };
    const auto wanted = picture(strips({false, true, true, false, false, true, true, true}));
    CHECK(std::ranges::any_of(wanted, [](auto v) { return v > 100; }));

    const auto mesh = strips({true, true, true, true, true, true, true, true});
    CHECK(picture(mesh) != wanted);
    mesh->rowGroups.emplace(std::vector{group(1, 2), group(5, 1), group(6, 2)});
    CHECK(picture(mesh) == wanted);
    CHECK(renderer.info().render.calls == 2);// groups in a row go as one

    // Rows past the count are not drawn, whatever a group says.
    mesh->setCount(6);
    CHECK(picture(mesh) == picture(strips({false, true, true, false, false, true, false, false})));
    mesh->setCount(8);

    mesh->rowGroups->clear();
    CHECK(picture(mesh) == picture(strips({})));
    mesh->rowGroups.reset();
    CHECK(picture(mesh) == picture(strips({true, true, true, true, true, true, true, true})));
}

TEST_CASE("a group out of view is not drawn, and still casts its shadow into it") {

    GLRenderer renderer(glCanvas());
    renderer.shadowMap().enabled = true;
    auto scene = Scene::create();
    scene->background = Color(0, 0, 0);
    scene->add(AmbientLight::create(0xffffff, 0.3f));
    auto light = DirectionalLight::create(0xffffff, 2.f);
    light->position.set(10, 10, 0);// from the side: what stands at x = 6 shades what lies at x = 0
    light->castShadow = true;
    auto* box = light->shadow->camera->as<OrthographicCamera>();
    box->left = box->bottom = -12;
    box->right = box->top = 12;
    box->nearPlane = 0.1f;
    box->farPlane = 40;
    scene->add(light);
    auto ground = Mesh::create(PlaneGeometry::create(30, 30), MeshStandardMaterial::create());
    ground->rotateX(-math::PI / 2);
    ground->receiveShadow = true;
    scene->add(ground);

    auto mesh = InstancedMesh::create(BoxGeometry::create(1, 1, 1), MeshStandardMaterial::create(), 3);
    mesh->castShadow = true;
    mesh->frustumCulled = false;
    const std::array<Vector3, 3> places{Vector3{1.5f, 0.5f, 1.f}, Vector3{6.f, 6.f, 0.f}, Vector3{40.f, 0.5f, 0.f}};
    for (unsigned int i = 0; i < 3; ++i) mesh->setMatrixAt(i, Matrix4().makeTranslation(places[i]));
    scene->add(mesh);

    // Straight down on 4 by 4 metres: the first box, and the shadow of the second. The third is in no view at all.
    OrthographicCamera camera{-2, 2, 2, -2, 0.1f, 5};
    camera.position.y = 4;
    camera.lookAt({0, 0, 0});
    const auto picture = [&] {
        renderer.render(*scene, camera);
        return renderer.readRGBPixels();
    };
    const auto wanted = picture();
    const auto calls = renderer.info().render.calls;
    std::vector<RowGroup> groups;
    for (unsigned int i = 0; i < 3; ++i) groups.push_back({i, 1, Sphere(places[i], 0.87f)});
    mesh->rowGroups = groups;
    CHECK(picture() == wanted);
    CHECK(renderer.info().render.calls == calls);

    // Without the second the ground is lit where its shadow lay, so it was there.
    mesh->rowGroups->erase(mesh->rowGroups->begin() + 1);
    CHECK(picture() != wanted);

    // The mesh moves, and its groups with it.
    mesh->rowGroups = groups;
    mesh->position.x = -0.5f;
    const auto moved = picture();
    mesh->rowGroups.reset();
    CHECK(moved == picture());
}
