// A geometry whose attributes are replaced, rather than written and marked with
// needsUpdate, draws the new ones and does not keep the old ones' GL buffers.
//
// setFromPoints, setAttribute and setIndex each make a new attribute, at
// version 0. The GL buffers were filed under the attribute's address: the old
// buffer stayed for good, and a new attribute allocated where the old one had
// been was taken for it, up to date, and drawn with the old data.

#include "gl_test_helpers.hpp"

using namespace gltest;

namespace {

    constexpr int kRounds = 300;

    std::shared_ptr<OrthographicCamera> frontCamera() {

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
        camera->position.z = 5;
        return camera;
    }

    // Average brightness of the left and of the right half.
    std::pair<double, double> halves(const std::vector<unsigned char>& pixels) {

        double left = 0, right = 0;
        for (int y = 0; y < RT_HEIGHT; ++y) {
            for (int x = 0; x < RT_WIDTH; ++x) {
                (x < RT_WIDTH / 2 ? left : right) += pixels[(y * RT_WIDTH + x) * 3];
            }
        }
        return {left / (PIXEL_COUNT / 2), right / (PIXEL_COUNT / 2)};
    }

    void checkHalf(const std::vector<unsigned char>& pixels, bool right) {

        const auto [l, r] = halves(pixels);
        INFO("left " << l << ", right " << r);
        CHECK((right ? r : l) > 200);
        CHECK((right ? l : r) < 20);
    }

    // Two triangles over the left or the right half of the view.
    std::vector<float> halfSquare(bool right) {

        const float a = right ? 0.f : -1.f, b = right ? 1.f : 0.f;
        return {a, -1, 0, b, -1, 0, b, 1, 0, a, -1, 0, b, 1, 0, a, 1, 0};
    }

}// namespace

TEST_CASE("GL: a replaced position attribute is drawn") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();
    auto geometry = BufferGeometry::create();
    auto mesh = Mesh::create(geometry, MeshBasicMaterial::create());
    mesh->frustumCulled = false;
    scene->add(mesh);

    // The old attribute is let go of each time, so that the next may be
    // allocated where it was.
    for (int i = 0; i < kRounds; ++i) {
        INFO("round " << i);
        const bool right = i % 2 == 1;
        geometry->setAttribute("position", FloatBufferAttribute::create(halfSquare(right), 3));
        renderer.render(*scene, *camera);
        checkHalf(renderer.readRGBPixels(), right);
    }
}

TEST_CASE("GL: a replaced attribute's buffer is freed") {

    // Asked of the renderer, attribute by attribute. The buffers' names do not
    // tell: one driver hands a deleted name out again, another counts on.
    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();
    auto geometry = BufferGeometry::create();
    auto mesh = Mesh::create(geometry, MeshBasicMaterial::create());
    mesh->frustumCulled = false;
    scene->add(mesh);

    std::vector<std::shared_ptr<BufferAttribute>> given;
    for (int i = 0; i < 10; ++i) {
        INFO("round " << i);
        const std::shared_ptr<BufferAttribute> position = FloatBufferAttribute::create(halfSquare(false), 3);
        CHECK_FALSE(renderer.getGlBufferId(*position));
        geometry->setAttribute("position", position);
        renderer.render(*scene, *camera);
        CHECK(renderer.getGlBufferId(*position));
        for (const auto& old : given) CHECK_FALSE(renderer.getGlBufferId(*old));
        given.push_back(position);
    }
}

TEST_CASE("GL: a replaced index is drawn") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();

    std::vector<float> positions;
    for (const bool right : {false, true}) {
        const auto half = halfSquare(right);
        positions.insert(positions.end(), half.begin(), half.end());
    }
    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
    auto mesh = Mesh::create(geometry, MeshBasicMaterial::create());
    scene->add(mesh);

    for (int i = 0; i < kRounds; ++i) {
        INFO("round " << i);
        const bool right = i % 2 == 1;
        const unsigned int o = right ? 6 : 0;
        geometry->setIndex(std::vector<unsigned int>{o, o + 1, o + 2, o + 3, o + 4, o + 5});
        renderer.render(*scene, *camera);
        checkHalf(renderer.readRGBPixels(), right);
    }
}

TEST_CASE("GL: a wireframe follows a replaced index and replaced positions") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();
    auto geometry = BufferGeometry::create();
    auto material = MeshBasicMaterial::create();
    material->wireframe = true;
    auto mesh = Mesh::create(geometry, material);
    mesh->frustumCulled = false;
    scene->add(mesh);

    const auto lit = [&](bool right) {
        renderer.render(*scene, *camera);
        const auto [l, r] = halves(renderer.readRGBPixels());
        INFO("left " << l << ", right " << r);
        CHECK((right ? r : l) > 5);
        CHECK((right ? l : r) < 5);
    };

    // one triangle, then two: the edges of the second come from the new count
    geometry->setAttribute("position", FloatBufferAttribute::create({-0.9f, -0.9f, 0, -0.1f, -0.9f, 0, -0.1f, 0.9f, 0}, 3));
    lit(false);
    geometry->setAttribute("position", FloatBufferAttribute::create({0, 0, 0, 0, 0, 0, 0, 0, 0,
                                                                     0.1f, -0.9f, 0, 0.9f, -0.9f, 0, 0.9f, 0.9f, 0}, 3));
    lit(true);

    geometry->setAttribute("position", FloatBufferAttribute::create({-0.9f, -0.9f, 0, -0.1f, -0.9f, 0, -0.1f, 0.9f, 0,
                                                                     0.1f, -0.9f, 0, 0.9f, -0.9f, 0, 0.9f, 0.9f, 0}, 3));
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2});
    lit(false);
    geometry->setIndex(std::vector<unsigned int>{3, 4, 5});
    lit(true);
}

TEST_CASE("GL: an attribute two geometries share outlives the one that lets go of it") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();

    std::shared_ptr<BufferAttribute> shared = FloatBufferAttribute::create(halfSquare(false), 3);
    auto a = BufferGeometry::create();
    a->setAttribute("position", shared);
    auto b = BufferGeometry::create();
    b->setAttribute("position", shared);
    auto meshA = Mesh::create(a, MeshBasicMaterial::create());
    auto meshB = Mesh::create(b, MeshBasicMaterial::create());
    scene->add(meshA);
    scene->add(meshB);
    renderer.render(*scene, *camera);
    checkHalf(renderer.readRGBPixels(), false);

    // a moves on to another attribute, b keeps the shared one and edits it
    a->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(18, 0.f), 3));
    renderer.render(*scene, *camera);
    checkHalf(renderer.readRGBPixels(), false);

    shared->typed<float>()->array() = halfSquare(true);
    shared->needsUpdate();
    b->computeBoundingSphere();
    renderer.render(*scene, *camera);
    checkHalf(renderer.readRGBPixels(), true);

    // and the same when a is disposed of
    a->setAttribute("position", shared);
    renderer.render(*scene, *camera);
    scene->remove(*meshA);
    a->dispose();
    shared->typed<float>()->array() = halfSquare(false);
    shared->needsUpdate();
    b->computeBoundingSphere();
    renderer.render(*scene, *camera);
    checkHalf(renderer.readRGBPixels(), false);
}

TEST_CASE("GL: an index edited in place is drawn under every program") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();

    std::vector<float> positions;
    for (const bool right : {false, true}) {
        const auto half = halfSquare(right);
        positions.insert(positions.end(), half.begin(), half.end());
    }
    auto geometry = BufferGeometry::create();
    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));
    geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 3, 4, 5});

    // Two programs, so two vertex arrays, and each misses the edits made while
    // the other one draws.
    auto basic = MeshBasicMaterial::create();
    auto custom = ShaderMaterial::create();
    custom->vertexShader = "void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }";
    custom->fragmentShader = "void main() { gl_FragColor = vec4(1.0); }";
    auto mesh = Mesh::create(geometry, basic);
    mesh->frustumCulled = false;
    scene->add(mesh);

    for (int i = 0; i < 12; ++i) {
        INFO("round " << i);
        const bool right = i % 2 == 1;
        const unsigned int o = right ? 6 : 0;
        auto* index = geometry->getIndex();
        index->array() = {o, o + 1, o + 2, o + 3, o + 4, o + 5};
        index->needsUpdate();
        mesh->setMaterial(i % 3 == 0 ? std::shared_ptr<Material>(custom) : basic);
        renderer.render(*scene, *camera);
        checkHalf(renderer.readRGBPixels(), right);
    }
}

TEST_CASE("GL: a geometry disposed of while it is drawn is still watched") {

    GLRenderer renderer(glCanvas());
    const auto camera = frontCamera();
    auto scene = Scene::create();
    {
        auto geometry = BufferGeometry::create();
        geometry->setAttribute("position", FloatBufferAttribute::create(halfSquare(false), 3));
        auto mesh = Mesh::create(geometry, MeshBasicMaterial::create());
        mesh->frustumCulled = false;
        bool once = true;
        mesh->onBeforeRender = [&once](void*, Object3D*, Camera*, BufferGeometry* drawn, Material*, std::optional<GeometryGroup>) {
            if (once) drawn->dispose();
            once = false;
        };
        scene->add(mesh);

        renderer.render(*scene, *camera);
        checkHalf(renderer.readRGBPixels(), false);
        // uploaded again, so counted again, and its end will be heard of
        CHECK(renderer.info().memory.geometries == 1);
        renderer.render(*scene, *camera);
        checkHalf(renderer.readRGBPixels(), false);
        scene->remove(*mesh);
    }
    CHECK(renderer.info().memory.geometries == 0);
}
