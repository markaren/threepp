// A glTF normal map on GLRenderer leans the surface the way the map says, with
// and without a TANGENT attribute.
//
// Without vertex tangents GL builds a normal map's frame from the surface's
// derivatives (perturbNormal2Arb), with the bitangent along +v. glTF runs v
// down the picture (its UV origin is the top-left corner), so the map's green
// channel, which points up the picture, came out pointing down it, and creases
// rendered as ridges. The glTF loader now marks its textures decoded top-down
// (Texture::flipY false) and GL negates the map's y for them; vertex tangents
// carry their own bitangent and get no flip. The fixture is
// gltf_relief_quad.hpp: a quad whose normal map leans it up the picture
// (world +Y), lit once from above and once from below.
//
//   1. No TANGENT: brighter lit from above.
//   2. TANGENT, which GL leaves alone unless vertexTangents is on: the same.
//   3. TANGENT with vertexTangents on, the frame from the attribute: the same
//      again, so the attribute's bitangent is not flipped a second time.
//   4. The clearcoat normal map: its highlight sits where the map says.
//   5. A bottom-up normal map (Texture::flipY true, TextureLoader's default)
//      on a PlaneGeometry, whose v runs up the picture: as before.
//
// VulkanGltfNormalMap_test checks the same quad on Vulkan.

#include "gl_test_helpers.hpp"

#include "../gltf_relief_quad.hpp"

#include "threepp/materials/MeshPhysicalMaterial.hpp"

namespace {

    // The quad fills the frame of an orthographic view along -Z; the mean
    // brightness of the middle of it under one light from `towardsLight`.
    double litMiddle(const std::shared_ptr<Object3D>& object, const Vector3& towardsLight) {
        Scene scene;
        scene.add(object);
        auto light = DirectionalLight::create(Color(1, 1, 1), 2.f);
        light->position.copy(towardsLight).multiplyScalar(5.f);
        scene.add(light);

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10.f);
        camera->position.set(0, 0, 3);
        camera->lookAt(Vector3());

        const auto px = renderWithGL(scene, *camera, Color(0, 0, 0));
        double sum = 0;
        int n = 0;
        for (int y = RT_HEIGHT / 4; y < 3 * RT_HEIGHT / 4; ++y) {
            for (int x = RT_WIDTH / 4; x < 3 * RT_WIDTH / 4; ++x) {
                const size_t i = (static_cast<size_t>(y) * RT_WIDTH + x) * 3;
                sum += px[i] + px[i + 1] + px[i + 2];
                ++n;
            }
        }
        return sum / (3.0 * n);
    }

    struct Lit {
        double above = 0, below = 0;
    };

    Lit litBothWays(const std::shared_ptr<Object3D>& object, bool clearcoat = false) {
        return {litMiddle(object, reliefquad::lightAbove(clearcoat)),
                litMiddle(object, reliefquad::lightBelow(clearcoat))};
    }

}// namespace

TEST_CASE("A glTF normal map without TANGENT leans the surface up the picture on GL") {

    auto mesh = reliefquad::load({});
    REQUIRE(mesh);
    auto* material = mesh->materialAs<MeshStandardMaterial>();
    REQUIRE(material);
    REQUIRE(material->normalMap);
    CHECK_FALSE(material->normalMap->flipY);

    const auto lit = litBothWays(mesh);
    INFO("lit from above " << lit.above << ", from below " << lit.below);
    CHECK(lit.above > 2.0 * lit.below);

    // The loader's old output, the flag left at its default: the test sees the
    // relief come out upside down.
    material->normalMap->flipY = true;
    const auto old = litBothWays(mesh);
    INFO("flipY true: lit from above " << old.above << ", from below " << old.below);
    CHECK(old.below > 2.0 * old.above);
}

TEST_CASE("A glTF normal map with TANGENT leans the surface up the picture on GL") {

    auto mesh = reliefquad::load({.tangents = true});
    REQUIRE(mesh);
    REQUIRE(mesh->geometry()->hasAttribute("tangent"));

    const auto lit = litBothWays(mesh);
    INFO("lit from above " << lit.above << ", from below " << lit.below);
    CHECK(lit.above > 2.0 * lit.below);
}

TEST_CASE("A glTF normal map read through vertex tangents is not flipped twice") {

    auto mesh = reliefquad::load({.tangents = true});
    REQUIRE(mesh);
    auto* material = mesh->materialAs<MeshStandardMaterial>();
    REQUIRE(material);
    const auto derivatives = litBothWays(mesh);

    material->vertexTangents = true;
    material->needsUpdate();
    const auto attribute = litBothWays(mesh);

    INFO("derivatives: above " << derivatives.above << ", below " << derivatives.below
                               << "; vertex tangents: above " << attribute.above << ", below " << attribute.below);
    CHECK(attribute.above > 2.0 * attribute.below);
    // A flat quad: the two frames are the same frame.
    CHECK(std::abs(attribute.above - derivatives.above) < 2.0);
    CHECK(std::abs(attribute.below - derivatives.below) < 2.0);
}

TEST_CASE("A glTF clearcoat normal map leans the coat up the picture on GL") {

    auto mesh = reliefquad::load({.clearcoat = true});
    REQUIRE(mesh);
    auto* material = mesh->materialAs<MeshPhysicalMaterial>();
    REQUIRE(material);
    REQUIRE(material->clearcoatNormalMap);
    REQUIRE_FALSE(material->normalMap);

    const auto lit = litBothWays(mesh, true);
    INFO("coat highlight lit from above " << lit.above << ", from below " << lit.below);
    CHECK(lit.above > 2.0 * lit.below);
}

TEST_CASE("A bottom-up normal map on v-up UVs keeps its reading on GL") {

    // The OpenGL convention TextureLoader decodes for: v runs up the picture,
    // which PlaneGeometry's UVs do too. A uniform map, so the row order of
    // the four texels themselves does not matter, only the flag.
    std::vector<unsigned char> texel;
    for (int i = 0; i < 4; ++i) {
        texel.insert(texel.end(), {128, 204, 230, 255});
    }
    auto normalMap = Texture::create(Image(std::move(texel), 2, 2));
    normalMap->needsUpdate();
    REQUIRE(normalMap->flipY);

    auto material = MeshStandardMaterial::create();
    material->color = Color(1, 1, 1);
    material->roughness = 1.f;
    material->metalness = 0.f;
    material->normalMap = normalMap;
    auto plane = Mesh::create(PlaneGeometry::create(2, 2), material);

    const auto lit = litBothWays(plane);
    INFO("lit from above " << lit.above << ", from below " << lit.below);
    CHECK(lit.above > 2.0 * lit.below);
}
