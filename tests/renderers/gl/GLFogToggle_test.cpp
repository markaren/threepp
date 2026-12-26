// Adding fog to a scene that had none, and taking it away again.
//
// USE_FOG is a compile-time define, so the program has to be rebuilt when a
// scene's fog appears or disappears. The guard that decides this required BOTH
// the scene's current fog AND the fog the program was built with to be present:
//
//   else if (fog && material->fog && materialProperties->fog && !(fog == ...))
//
// which is exactly the two transitions it cannot see. Starting fogless and
// assigning Scene::fog left USE_FOG undefined, so the fog never appeared; starting
// with fog and clearing it left the old program in place, so the fog never went
// away. r129 compares `materialProperties.fog !== fog`, where either side may be
// null, and so catches both.
//
// The same renderer and the same material instance are reused across the renders
// on purpose: these are cached per material, and building a fresh renderer for
// each frame is what hides the bug.

#include "gl_test_helpers.hpp"

#include "threepp/lights/AmbientLight.hpp"
#include "threepp/scenes/Fog.hpp"
#include "threepp/scenes/FogExp2.hpp"

namespace {

    // A plane filling the frame, well beyond the fog's far distance, so a fogged
    // render reads essentially the fog colour and an unfogged one reads the
    // material colour.
    struct Fixture {
        std::shared_ptr<Scene> scene;
        std::shared_ptr<MeshBasicMaterial> material;
        std::shared_ptr<PerspectiveCamera> camera;
    };

    Fixture makeFixture() {
        Fixture f;
        f.scene = Scene::create();
        f.material = MeshBasicMaterial::create();
        f.material->color = Color(0x000000);// black, so fog can only brighten
        f.scene->add(Mesh::create(PlaneGeometry::create(400.f, 400.f), f.material));
        f.scene->add(AmbientLight::create(0xffffff, math::PI));// fog is as bright as the light in it

        f.camera = PerspectiveCamera::create(50, 1.f, 0.1f, 1000.f);
        f.camera->position.set(0, 0, 60.f);
        f.camera->lookAt(Vector3{0, 0, 0});
        return f;
    }

    // Fog colour is white and the plane is black, so "is it fogged" is just "is it
    // bright" — no colour-space subtlety needed.
    Fog whiteFog() {
        return Fog(Color(0xffffff), 1.f, 20.f);
    }

}// namespace

TEST_CASE("fog assigned after the first render takes effect") {

    auto f = makeFixture();
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    renderer.render(*f.scene, *f.camera);
    const double unfogged = avgBrightness(renderer.readRGBPixels());

    f.scene->fog = whiteFog();
    renderer.render(*f.scene, *f.camera);
    const double fogged = avgBrightness(renderer.readRGBPixels());

    INFO("no fog " << unfogged << " -> fog assigned " << fogged);
    REQUIRE(unfogged < 20.0);// the black plane really is black to start with
    CHECK(fogged > 150.0);   // and white fog really does cover it
}

TEST_CASE("fog cleared after the first render stops being applied") {

    auto f = makeFixture();
    f.scene->fog = whiteFog();

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    renderer.render(*f.scene, *f.camera);
    const double fogged = avgBrightness(renderer.readRGBPixels());

    f.scene->fog = std::nullopt;
    renderer.render(*f.scene, *f.camera);
    const double cleared = avgBrightness(renderer.readRGBPixels());

    INFO("fog " << fogged << " -> fog cleared " << cleared);
    REQUIRE(fogged > 150.0);
    CHECK(cleared < 20.0);
}

// What a program holds of the fog is that it is there and its kind. Its colour
// and range are uniforms: a fog that is animated keeps its program and has to
// show its new values all the same.
TEST_CASE("a fog whose range changes after the first render is drawn with the new range") {

    auto f = makeFixture();
    f.scene->fog = whiteFog();

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    renderer.render(*f.scene, *f.camera);
    const double fogged = avgBrightness(renderer.readRGBPixels());

    // The same kind of fog, so thin that the plane's 60 units hold next to none.
    f.scene->fog = Fog(Color(0xffffff), 1.f, 100000.f);
    renderer.render(*f.scene, *f.camera);
    const double thinned = avgBrightness(renderer.readRGBPixels());

    INFO("fog over the plane " << fogged << " -> thin fog " << thinned);
    REQUIRE(fogged > 150.0);
    CHECK(thinned < 20.0);
}

// FOG_EXP2 is a compile-time define as USE_FOG is, so one kind of fog swapped
// for the other needs the other program. Each fog below is chosen so that the
// program of the wrong kind, fed this fog's uniforms, draws the opposite.
TEST_CASE("a fog swapped for the other kind is drawn as that kind") {

    auto f = makeFixture();
    f.scene->fog = Fog(Color(0xffffff), 1.f, 100000.f);// linear, next to none

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    renderer.render(*f.scene, *f.camera);
    const double linearClear = avgBrightness(renderer.readRGBPixels());

    f.scene->fog = FogExp2(Color(0xffffff), 0.2f);// opaque at the plane's 60 units
    renderer.render(*f.scene, *f.camera);
    const double expFogged = avgBrightness(renderer.readRGBPixels());

    f.scene->fog = Fog(Color(0xffffff), 1.f, 100000.f);
    renderer.render(*f.scene, *f.camera);
    const double linearAgain = avgBrightness(renderer.readRGBPixels());

    INFO("linear " << linearClear << " -> exponential " << expFogged << " -> linear " << linearAgain);
    REQUIRE(linearClear < 20.0);
    CHECK(expFogged > 150.0);
    CHECK(linearAgain < 20.0);
}
