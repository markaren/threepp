// A material whose type is neither one of the built-in ones nor a ShaderMaterial has no
// shader for the renderer to take: ProgramParameters went for the ShaderMaterial's source
// through a null pointer. It is an error to say so, by the type's name.

#include "gl_test_helpers.hpp"

#include <catch2/matchers/catch_matchers_string.hpp>

namespace {

    class MadeUpMaterial: public Material {

    public:
        [[nodiscard]] const std::string& type() const override {
            static const std::string name = "MadeUpMaterial";
            return name;
        }

    protected:
        std::shared_ptr<Material> createDefault() const override {
            return std::make_shared<MadeUpMaterial>();
        }
    };

}// namespace

TEST_CASE("GL: a material of a type the renderer has no shader for is refused by name") {

    auto scene = Scene::create();
    scene->add(Mesh::create(PlaneGeometry::create(2, 2), std::make_shared<MadeUpMaterial>()));

    auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
    camera->position.z = 1;

    GLRenderer renderer(glCanvas());
    REQUIRE_THROWS_WITH(renderer.render(*scene, *camera), Catch::Matchers::ContainsSubstring("MadeUpMaterial"));
}
