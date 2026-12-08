// Morph targets: how many apply, where their data is read from, what an
// influence means, and the shadows morphed meshes cast.
//
// The targets live in a float texture array, one layer per target, read by
// gl_VertexID (three.js r186). Before that they went in vertex attributes, which
// held eight targets, or four with morph normals; the rest were dropped.
//
// The older cases come from two defects of the attribute path, both of which a
// port can bring back: a NEGATIVE influence was dropped, though it extrapolates
// away from its target (base * (1 - sum) + sum(target * influence) with
// morphTargetsRelative false, so influence -1 is 2*base - target); and objects
// sharing a geometry took each other's influences, or read past the end of the
// morph list, when their influence arrays differed in length.

#include "gl_test_helpers.hpp"

#include <cstdint>

namespace {

    constexpr float kBaseX = 0.f;
    constexpr float kTargetX = 1.2f;

    // half the side of the quads in the many-target cases
    constexpr float kSmall = 0.25f;

    std::vector<float> quadAt(float cx, float cy = 0.f, float half = 0.35f) {
        return {cx - half, cy - half, 0.f, cx + half, cy - half, 0.f, cx + half, cy + half, 0.f,
                cx - half, cy - half, 0.f, cx + half, cy + half, 0.f, cx - half, cy + half, 0.f};
    }

    std::shared_ptr<BufferGeometry> morphingQuad() {
        auto geo = BufferGeometry::create();
        geo->setAttribute("position", FloatBufferAttribute::create(quadAt(kBaseX), 3));
        geo->morphTargetsRelative = false;

        auto* targets = geo->getOrCreateMorphAttribute("position");
        targets->push_back(FloatBufferAttribute::create(quadAt(kTargetX), 3));
        return geo;
    }

    // The same xyz for each of a quad's six vertices.
    std::vector<float> sixOf(float x, float y, float z) {
        std::vector<float> out;
        for (int i = 0; i < 6; ++i) out.insert(out.end(), {x, y, z});
        return out;
    }

    // A quad at (cx, cy) with relative targets: target i moves it steps[i] to
    // the right.
    std::shared_ptr<BufferGeometry> steppingQuad(float cx, float cy, const std::vector<float>& steps) {
        auto geo = BufferGeometry::create();
        geo->setAttribute("position", FloatBufferAttribute::create(quadAt(cx, cy, kSmall), 3));
        geo->morphTargetsRelative = true;

        auto* targets = geo->getOrCreateMorphAttribute("position");
        for (const float step : steps) {
            targets->push_back(FloatBufferAttribute::create(sixOf(step, 0.f, 0.f), 3));
        }
        return geo;
    }

    std::shared_ptr<MeshBasicMaterial> morphingMaterial() {
        auto mat = MeshBasicMaterial::create();
        mat->color = Color(0xffffff);
        mat->morphTargets = true;
        return mat;
    }

    std::shared_ptr<Mesh> fullyMorphed(const std::shared_ptr<BufferGeometry>& geo, const std::shared_ptr<Material>& mat) {
        auto mesh = Mesh::create(geo, mat);
        mesh->morphTargetInfluences().assign(geo->getMorphAttribute("position")->size(), 1.f);
        return mesh;
    }

    // on the camera's side, so a quad facing the camera is fully lit
    std::shared_ptr<DirectionalLight> facingLight() {
        auto light = DirectionalLight::create(0xffffff);
        light->position.set(0, 0, 1);
        return light;
    }

    PerspectiveCamera testCamera() {
        PerspectiveCamera camera(50, 1.f, 0.1f, 100.f);
        camera.position.set(0, 0, 4.f);
        return camera;
    }

    std::vector<unsigned char> draw(GLRenderer& renderer, Scene& scene) {
        auto camera = testCamera();
        renderer.render(scene, camera);
        return renderer.readRGBPixels();
    }

    std::vector<unsigned char> drawOnce(Scene& scene, const Color& clearColor = Color(0x000000)) {
        auto camera = testCamera();
        return renderWithGL(scene, camera, clearColor);
    }

    // What morphing should arrive at: plain quads, built where it should put
    // them.
    std::vector<unsigned char> plainQuads(const std::vector<Vector2>& centres, const std::shared_ptr<Material>& mat) {
        auto scene = Scene::create();
        for (const auto& c : centres) {
            auto geo = BufferGeometry::create();
            geo->setAttribute("position", FloatBufferAttribute::create(quadAt(c.x, c.y, kSmall), 3));
            scene->add(Mesh::create(geo, mat));
        }
        return drawOnce(*scene);
    }

    std::vector<unsigned char> plainQuad(float cx) {
        auto mat = MeshBasicMaterial::create();
        mat->color = Color(0xffffff);
        return plainQuads({{cx, 0.f}}, mat);
    }

    // Pixels that differ by more than rounding.
    int differingPixels(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
        REQUIRE(a.size() == b.size());
        int count = 0;
        for (size_t i = 0; i < a.size(); i += 3) {
            if (std::abs(a[i] - b[i]) > 8 || std::abs(a[i + 1] - b[i + 1]) > 8 || std::abs(a[i + 2] - b[i + 2]) > 8) {
                ++count;
            }
        }
        return count;
    }

    // Edge pixels may round differently when the GPU does the addition.
    constexpr int kEdgeSlack = 4;

    // Mean x of the lit pixels, in pixels from the left edge. The quad is the
    // only thing drawn, so this is its centre.
    double quadCentreX(const std::vector<unsigned char>& px) {
        return avgXPosition(px, RT_WIDTH, RT_HEIGHT);
    }

    double renderAtInfluence(float influence, size_t influenceCount = 1) {
        auto scene = Scene::create();

        auto mesh = Mesh::create(morphingQuad(), morphingMaterial());
        mesh->morphTargetInfluences() = std::vector<float>(influenceCount, 0.f);
        mesh->morphTargetInfluences()[0] = influence;
        scene->add(mesh);

        return quadCentreX(drawOnce(*scene));
    }

    // Which way a shadow case goes through the shadow pass.
    struct ShadowSetup {
        ShadowMap type = ShadowMap::PFC;
        bool pointLight = false;
        bool cutout = false; // an alpha-tested caster has a depth material of its own
        bool clipped = false;// and so has one whose shadow is clipped
    };

    std::shared_ptr<BufferGeometry> plainGeometry(float cx, float cy) {
        auto geo = BufferGeometry::create();
        geo->setAttribute("position", FloatBufferAttribute::create(quadAt(cx, cy, kSmall), 3));
        return geo;
    }

    // A caster that writes neither colour nor depth: all the picture shows of
    // it is its shadow. Every target it has is fully on.
    std::shared_ptr<Mesh> shadowCaster(const std::shared_ptr<BufferGeometry>& geo, bool morphing, const ShadowSetup& setup) {
        auto mat = MeshBasicMaterial::create();
        mat->colorWrite = false;
        mat->depthWrite = false;
        mat->side = Side::Double;
        mat->morphTargets = morphing;
        if (setup.cutout) {
            mat->map = makeUniformTexture(255, 255, 255);
            mat->map->needsUpdate();
            mat->alphaTest = 0.5f;
        }
        if (setup.clipped) {
            mat->clippingPlanes = {Plane(Vector3(0, 1, 0), 10.f)};// clips nothing
            mat->clipShadows = true;
        }

        auto mesh = Mesh::create(geo, mat);
        mesh->castShadow = true;
        if (const auto* targets = geo->getMorphAttribute("position")) {
            mesh->morphTargetInfluences().assign(targets->size(), 1.f);
        }
        return mesh;
    }

    // The casters in front of a wall facing the camera, lit along the view, so
    // that each shadow lands right behind its caster.
    std::shared_ptr<Scene> shadowScene(const std::vector<std::shared_ptr<Mesh>>& casters, const ShadowSetup& setup) {
        auto scene = Scene::create();

        auto wall = Mesh::create(PlaneGeometry::create(8.f, 8.f), MeshLambertMaterial::create());
        wall->position.z = -1;
        wall->receiveShadow = true;
        scene->add(wall);

        for (const auto& caster : casters) scene->add(caster);

        if (setup.pointLight) {
            auto light = PointLight::create(0xffffff);
            light->position.set(0, 0, 3);
            light->castShadow = true;
            scene->add(light);
        } else {
            auto light = DirectionalLight::create(0xffffff);
            light->position.set(0, 0, 4);
            light->castShadow = true;
            scene->add(light);
        }

        return scene;
    }

    void enableShadows(GLRenderer& renderer, const ShadowSetup& setup) {
        renderer.setClearColor(Color(0x000000));
        renderer.shadowMap().enabled = true;
        renderer.shadowMap().type = setup.type;
        renderer.localClippingEnabled = setup.clipped;
    }

    std::vector<unsigned char> drawShadows(const std::vector<std::shared_ptr<Mesh>>& casters, const ShadowSetup& setup) {
        auto scene = shadowScene(casters, setup);
        GLRenderer renderer(glCanvas());
        enableShadows(renderer, setup);
        return draw(renderer, *scene);
    }

    // Soft shadow edges round differently here and there.
    constexpr int kShadowSlack = 8;

}// namespace

TEST_CASE("a positive morph influence moves the geometry toward its target") {

    const double at0 = renderAtInfluence(0.f);
    const double at1 = renderAtInfluence(1.f);

    INFO("influence 0 -> centre x " << at0 << ", influence 1 -> " << at1);
    CHECK(at1 > at0 + 5.0);// the target is to the RIGHT of the base
}

TEST_CASE("a negative morph influence extrapolates away from the target") {

    const double at0 = renderAtInfluence(0.f);
    const double atMinus1 = renderAtInfluence(-1.f);

    // base*(1 - (-1)) + target*(-1) = 2*base - target, i.e. as far to the LEFT of
    // the base as the target is to its right. Dropped, this reads identical to
    // influence 0.
    INFO("influence 0 -> centre x " << at0 << ", influence -1 -> " << atMinus1);
    CHECK(atMinus1 < at0 - 5.0);
}

TEST_CASE("more influences than the geometry has morph targets is not fatal") {

    // One morph target on the geometry, four influences on the object. The extra
    // three index nothing; they must be ignored rather than read off the end.
    double centre = 0;
    REQUIRE_NOTHROW(centre = renderAtInfluence(1.f, 4));

    const double at1 = renderAtInfluence(1.f, 1);
    INFO("4 influences -> centre x " << centre << ", 1 influence -> " << at1);
    CHECK(std::abs(centre - at1) < 2.0);
}

TEST_CASE("a shorter influence array does not inherit a longer one's leftovers") {

    // Two meshes on ONE geometry. `longer` carries [0.5, 1]; `shorter` has the
    // single influence 0, so its second target must be at 0 too and not at what
    // the draw before left there.
    const double at0 = renderAtInfluence(0.f);

    auto geo = morphingQuad();
    geo->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(quadAt(kTargetX), 3));

    auto mat = morphingMaterial();

    auto longer = Mesh::create(geo, mat);
    longer->morphTargetInfluences() = {0.5f, 1.f};

    auto shorter = Mesh::create(geo, mat);
    shorter->morphTargetInfluences() = {0.f};

    auto scene = Scene::create();
    scene->add(longer);
    scene->add(shorter);

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    shorter->visible = false;
    draw(renderer, *scene);

    longer->visible = false;
    shorter->visible = true;
    const double centre = quadCentreX(draw(renderer, *scene));

    INFO("influence 0 alone -> centre x " << at0 << ", after a longer sibling -> " << centre);
    CHECK(std::abs(centre - at0) < 2.0);
}

TEST_CASE("every active morph target applies, however many there are") {

    // twenty targets, each moving the quad a twentieth of the way
    auto scene = Scene::create();
    scene->add(fullyMorphed(steppingQuad(-0.6f, 0.f, std::vector<float>(20, 0.06f)), morphingMaterial()));

    CHECK(differingPixels(drawOnce(*scene), plainQuad(0.6f)) <= kEdgeSlack);
}

TEST_CASE("each morph target reads its own data") {

    std::vector<float> steps;
    for (int i = 0; i < 40; ++i) steps.push_back(0.03f * static_cast<float>(i));

    auto mesh = Mesh::create(steppingQuad(-0.6f, 0.f, steps), morphingMaterial());
    mesh->morphTargetInfluences().assign(40, 0.f);
    mesh->morphTargetInfluences()[37] = 1.f;

    auto scene = Scene::create();
    scene->add(mesh);

    CHECK(differingPixels(drawOnce(*scene), plainQuad(-0.6f + 0.03f * 37)) <= kEdgeSlack);
}

TEST_CASE("every active morph normal applies") {

    // Twelve targets that move nothing and each turn the normal a twelfth of
    // the way from facing the light to side on, where it gets none.
    auto geo = steppingQuad(0.f, 0.f, std::vector<float>(12, 0.f));
    geo->setAttribute("normal", FloatBufferAttribute::create(sixOf(0.f, 0.f, 1.f), 3));
    for (int i = 0; i < 12; ++i) {
        geo->getOrCreateMorphAttribute("normal")->push_back(FloatBufferAttribute::create(sixOf(1.f / 12, 0.f, -1.f / 12), 3));
    }

    auto mat = MeshLambertMaterial::create();
    mat->color = Color(0xffffff);
    mat->morphTargets = true;
    mat->morphNormals = true;

    auto mesh = Mesh::create(geo, mat);
    mesh->morphTargetInfluences().assign(12, 0.f);

    auto scene = Scene::create();
    scene->add(mesh);
    scene->add(facingLight());

    // blue behind, so that a quad that went dark is told from a missing one
    const auto facing = centerPixel(drawOnce(*scene, Color(0x0000ff)), RT_WIDTH, RT_HEIGHT);

    mesh->morphTargetInfluences().assign(12, 1.f);
    const auto sideOn = centerPixel(drawOnce(*scene, Color(0x0000ff)), RT_WIDTH, RT_HEIGHT);

    INFO("facing the light " << facing.r << ", side on " << sideOn.r << " (blue " << sideOn.b << ")");
    CHECK(facing.r > 100);
    CHECK(sideOn.r < 10);
    CHECK(sideOn.b < 10);
}

TEST_CASE("a geometry too large for one texture row morphs every vertex") {

    // 301 x 301 vertices with positions and normals: several rows of any
    // texture width a GPU has today. The targets give each vertex data of its
    // own: half the size, facing the same way.
    auto geo = PlaneGeometry::create(1.2f, 1.2f, 300, 300);

    auto halved = geo->getAttribute<float>("position")->array();
    for (auto& v : halved) v *= 0.5f;
    geo->getOrCreateMorphAttribute("position")->push_back(FloatBufferAttribute::create(halved, 3));
    geo->getOrCreateMorphAttribute("normal")->push_back(FloatBufferAttribute::create(geo->getAttribute<float>("normal")->array(), 3));

    auto mat = MeshLambertMaterial::create();
    mat->color = Color(0xffffff);
    mat->morphTargets = true;
    mat->morphNormals = true;

    auto scene = Scene::create();
    scene->add(fullyMorphed(geo, mat));
    scene->add(facingLight());

    auto plain = MeshLambertMaterial::create();
    plain->color = Color(0xffffff);
    auto expected = Scene::create();
    expected->add(Mesh::create(PlaneGeometry::create(0.6f, 0.6f), plain));
    expected->add(facingLight());

    const auto reference = drawOnce(*expected);
    REQUIRE(countNonBlack(reference) > 50);
    CHECK(differingPixels(drawOnce(*scene), reference) <= kEdgeSlack);
}

TEST_CASE("meshes sharing a material morph by their own geometry's targets") {

    // Two geometries with one target each (one program between them), one with
    // twelve, and one with none. The map shares the draw's texture units with
    // the morph textures.
    auto map = makeUniformTexture(255, 0, 0);

    auto mat = morphingMaterial();
    mat->map = map;
    map->needsUpdate();

    auto plain = BufferGeometry::create();
    plain->setAttribute("position", FloatBufferAttribute::create(quadAt(0.9f, 0.f, kSmall), 3));

    auto scene = Scene::create();
    scene->add(fullyMorphed(steppingQuad(-0.8f, 1.f, {1.f}), mat));
    scene->add(fullyMorphed(steppingQuad(-0.8f, 0.f, {0.5f}), mat));
    scene->add(fullyMorphed(steppingQuad(-0.8f, -1.f, std::vector<float>(12, 0.1f)), mat));
    scene->add(Mesh::create(plain, mat));

    auto expectedMat = MeshBasicMaterial::create();
    expectedMat->map = map;
    const auto expected = plainQuads({{0.2f, 1.f}, {-0.3f, 0.f}, {0.4f, -1.f}, {0.9f, 0.f}}, expectedMat);
    REQUIRE(countNonBlack(expected) > 50);

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));
    renderer.checkShaderErrors = true;

    // the second frame is served by the programs the first one resolved
    CHECK(differingPixels(draw(renderer, *scene), expected) <= kEdgeSlack);
    CHECK(differingPixels(draw(renderer, *scene), expected) <= kEdgeSlack);
}

TEST_CASE("edited, replaced and added morph targets reach the next frame") {

    // the references first: each has a renderer of its own on this canvas
    const auto before = plainQuad(-0.2f);
    const auto edited = plainQuad(0.4f);
    const auto replaced = plainQuad(0.2f);
    const auto added = plainQuad(0.6f);

    auto geo = steppingQuad(-0.6f, 0.f, {0.4f});
    auto mesh = fullyMorphed(geo, morphingMaterial());
    auto scene = Scene::create();
    scene->add(mesh);

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    CHECK(differingPixels(draw(renderer, *scene), before) <= kEdgeSlack);

    auto* target = geo->getMorphAttribute("position")->at(0)->typed<float>();
    for (int i = 0; i < 6; ++i) target->setX(i, 1.f);
    target->needsUpdate();
    CHECK(differingPixels(draw(renderer, *scene), edited) <= kEdgeSlack);

    // a narrow, normalized attribute: 0.8 to the right
    std::vector<std::int16_t> narrow(18, 0);
    for (size_t i = 0; i < narrow.size(); i += 3) narrow[i] = 26214;
    geo->getMorphAttribute("position")->at(0) = Int16BufferAttribute::create(narrow, 3, true);
    CHECK(differingPixels(draw(renderer, *scene), replaced) <= kEdgeSlack);

    geo->getMorphAttribute("position")->push_back(FloatBufferAttribute::create(sixOf(0.4f, 0.f, 0.f), 3));
    mesh->morphTargetInfluences() = {1.f, 1.f};
    CHECK(differingPixels(draw(renderer, *scene), added) <= kEdgeSlack);
}

TEST_CASE("disposing a geometry frees its morph texture, and it can be drawn again") {

    auto geo = steppingQuad(-0.6f, 0.f, {1.2f});
    auto scene = Scene::create();
    scene->add(fullyMorphed(geo, morphingMaterial()));

    const auto expected = plainQuad(0.6f);

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));

    draw(renderer, *scene);
    const auto textures = renderer.info().memory.textures;

    geo->dispose();
    CHECK(renderer.info().memory.textures == textures - 1);

    CHECK(differingPixels(draw(renderer, *scene), expected) <= kEdgeSlack);
    CHECK(renderer.info().memory.textures == textures);
}

TEST_CASE("a morphed mesh casts the shadow of the shape it is drawn in") {

    const std::pair<const char*, ShadowSetup> setups[] = {
            {"PCF", {}},
            {"VSM", {.type = ShadowMap::VSM}},
            {"point light", {.pointLight = true}},
            {"alpha cutout", {.cutout = true}},
            {"clipped", {.clipped = true}}};

    for (const auto& [name, setup] : setups) {

        INFO(name);
        const auto atBase = drawShadows({shadowCaster(plainGeometry(-0.6f, 0.f), false, setup)}, setup);
        const auto atTarget = drawShadows({shadowCaster(plainGeometry(0.6f, 0.f), false, setup)}, setup);
        REQUIRE(differingPixels(atBase, atTarget) > 50);

        const auto morphed = drawShadows({shadowCaster(steppingQuad(-0.6f, 0.f, {1.2f}), true, setup)}, setup);
        CHECK(differingPixels(morphed, atTarget) <= kShadowSlack);
    }
}

TEST_CASE("each shadow follows its own caster's morph flag") {

    const std::pair<const char*, ShadowSetup> setups[] = {
            {"plain", {}},
            {"alpha cutout", {.cutout = true}},
            {"clipped", {.clipped = true}}};

    for (const auto& [name, setup] : setups) {

        INFO(name);
        const auto upperMoved = drawShadows({shadowCaster(plainGeometry(0.6f, 0.6f), false, setup),
                                             shadowCaster(plainGeometry(-0.6f, -0.6f), false, setup)},
                                            setup);
        const auto noneMoved = drawShadows({shadowCaster(plainGeometry(-0.6f, 0.6f), false, setup),
                                            shadowCaster(plainGeometry(-0.6f, -0.6f), false, setup)},
                                           setup);
        REQUIRE(differingPixels(upperMoved, noneMoved) > 50);

        // both geometries have a target; only the upper one's material says so
        auto upper = shadowCaster(steppingQuad(-0.6f, 0.6f, {1.2f}), true, setup);
        auto lower = shadowCaster(steppingQuad(-0.6f, -0.6f, {1.2f}), false, setup);
        auto scene = shadowScene({upper, lower}, setup);

        GLRenderer renderer(glCanvas());
        enableShadows(renderer, setup);

        CHECK(differingPixels(draw(renderer, *scene), upperMoved) <= kShadowSlack);

        // and the shadow follows when the flag changes
        upper->material()->as<MeshBasicMaterial>()->morphTargets = false;
        CHECK(differingPixels(draw(renderer, *scene), noneMoved) <= kShadowSlack);
    }
}

TEST_CASE("every material with morph targets compiles them and morphs") {

    const auto check = [](const std::string& name, auto mat) {
        // ten targets, more than the vertex attributes ever held
        auto geo = steppingQuad(-0.6f, 0.f, std::vector<float>(10, 0.12f));
        geo->setAttribute("normal", FloatBufferAttribute::create(sixOf(0.f, 0.f, 1.f), 3));
        for (int i = 0; i < 10; ++i) {
            geo->getOrCreateMorphAttribute("normal")->push_back(FloatBufferAttribute::create(sixOf(0.f, 0.f, 0.f), 3));
        }

        mat->morphTargets = true;
        mat->morphNormals = true;

        auto scene = Scene::create();
        scene->add(fullyMorphed(geo, mat));
        scene->add(AmbientLight::create(0xffffff));

        INFO(name);
        CHECK(std::abs(quadCentreX(drawOnce(*scene)) - quadCentreX(plainQuad(0.6f))) < 1.0);
    };

    check("MeshBasicMaterial", MeshBasicMaterial::create());
    check("MeshLambertMaterial", MeshLambertMaterial::create());
    check("MeshPhongMaterial", MeshPhongMaterial::create());
    check("MeshStandardMaterial", MeshStandardMaterial::create());
    check("MeshPhysicalMaterial", MeshPhysicalMaterial::create());

    auto points = PointsMaterial::create();
    points->color = Color(0xffffff);
    points->size = 4;
    points->sizeAttenuation = false;
    points->morphTargets = true;

    auto scene = Scene::create();
    auto geo = steppingQuad(-0.6f, 0.f, std::vector<float>(10, 0.12f));
    auto cloud = Points::create(geo, points);
    cloud->morphTargetInfluences().assign(10, 1.f);
    scene->add(cloud);

    INFO("PointsMaterial");
    CHECK(std::abs(quadCentreX(drawOnce(*scene)) - quadCentreX(plainQuad(0.6f))) < 2.0);
}
