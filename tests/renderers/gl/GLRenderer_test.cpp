// GLRenderer end-to-end pixel tests: clear/readback, material shading,
// transparency, fog, shadows, render targets, viewport/scissor.

#include "gl_test_helpers.hpp"
#include "threepp/materials/MeshDepthMaterial.hpp"
#include "threepp/textures/DepthTexture.hpp"
#include "threepp/ui/DrawList.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

TEST_CASE("GL: clear color produces expected pixels") {
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(1.0f, 0.0f, 0.0f));

    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, RenderTarget::Options{});
    renderer.setRenderTarget(target.get());

    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;
    renderer.render(*scene, *camera);

    auto pixels = renderer.readRGBPixels();
    REQUIRE(pixels.size() == DATA_SIZE);
    CHECK(allPixelsMatch(pixels, 255, 0, 0, 2));

    renderer.dispose();
}

TEST_CASE("GL: Phong specular produces brighter highlights than Lambert") {
    auto makeScene = [](bool usePhong) {
        auto scene = Scene::create();
        auto ambient = AmbientLight::create(Color(0x404040));
        scene->add(ambient);
        auto dirLight = DirectionalLight::create(Color(0xffffff), 1.0f);
        dirLight->position.set(0, 0, 1);
        scene->add(dirLight);

        auto geometry = SphereGeometry::create(1.0f, 32, 16);
        std::shared_ptr<Material> material;
        if (usePhong) {
            auto phong = MeshPhongMaterial::create();
            phong->color = Color(0x888888);
            phong->specular = Color(0xffffff);
            phong->shininess = 100.0f;
            material = phong;
        } else {
            auto lambert = MeshLambertMaterial::create();
            lambert->color = Color(0x888888);
            material = lambert;
        }
        auto mesh = Mesh::create(geometry, material);
        scene->add(mesh);
        return scene;
    };

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;
    Color clearColor(0x000000);

    auto glPhong = renderWithGL(*makeScene(true), *camera, clearColor);
    auto glLambert = renderWithGL(*makeScene(false), *camera, clearColor);

    auto glPhongAvg = averageColor(glPhong);
    auto glLambertAvg = averageColor(glLambert);
    double glPhongBright = (glPhongAvg.r + glPhongAvg.g + glPhongAvg.b) / 3.0;
    double glLambertBright = (glLambertAvg.r + glLambertAvg.g + glLambertAvg.b) / 3.0;
    CHECK(glPhongBright > glLambertBright);
}

TEST_CASE("GL: Standard material responds to roughness") {
    auto makeScene = [](float roughness) {
        auto scene = Scene::create();
        auto ambient = AmbientLight::create(Color(0x404040));
        scene->add(ambient);
        auto dirLight = DirectionalLight::create(Color(0xffffff), 1.0f);
        dirLight->position.set(0, 0, 1);
        scene->add(dirLight);

        auto geometry = SphereGeometry::create(1.0f, 32, 16);
        auto material = MeshStandardMaterial::create();
        material->color = Color(0xcccccc);
        material->roughness = roughness;
        material->metalness = 0.8f;
        auto mesh = Mesh::create(geometry, material);
        scene->add(mesh);
        return scene;
    };

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;
    Color clearColor(0x000000);

    auto maxBrightness = [](const std::vector<unsigned char>& px) {
        int maxVal = 0;
        for (size_t i = 0; i < px.size(); i += 3) {
            int brightness = px[i] + px[i + 1] + px[i + 2];
            maxVal = std::max(maxVal, brightness);
        }
        return maxVal;
    };

    auto glSmooth = renderWithGL(*makeScene(0.1f), *camera, clearColor);
    auto glRough = renderWithGL(*makeScene(0.9f), *camera, clearColor);
    CHECK(maxBrightness(glSmooth) > maxBrightness(glRough));
}

TEST_CASE("GL: depth ordering is consistent") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto scene = Scene::create();
    auto geom = BoxGeometry::create(2, 2, 2);

    auto greenMat = MeshBasicMaterial::create();
    greenMat->color = Color(0x00ff00);
    auto greenMesh = Mesh::create(geom, greenMat);
    greenMesh->position.z = -2;
    scene->add(greenMesh);

    auto redMat = MeshBasicMaterial::create();
    redMat->color = Color(0xff0000);
    auto redMesh = Mesh::create(geom, redMat);
    redMesh->position.z = 0;
    scene->add(redMesh);

    auto glPixels = renderWithGL(*scene, *camera, Color(0x000000));

    int cx = RT_WIDTH / 2, cy = RT_HEIGHT / 2;
    int i = (cy * RT_WIDTH + cx) * 3;
    CHECK(glPixels[i] > glPixels[i + 1]); // red > green at center
}

// A render target's depth buffer, when no depth texture is asked for, has 24
// bits as in three.js. A 16-bit one cannot tell two surfaces 5 cm apart at
// 30 m behind a 1 cm near plane (both land on the same depth step), so the
// far one, drawn second, wins the tie and shows through: a big room's far
// walls flickering through their pilasters. Multisampled or not.
TEST_CASE("GL: a render target's depth keeps surfaces 5 cm apart at 30 m in order") {
    auto camera = PerspectiveCamera::create(30, 1.0f, 0.01f, 100);

    auto scene = Scene::create();
    const auto wall = [&](const Color& color, float z) {
        auto mat = MeshBasicMaterial::create();
        mat->color = color;
        auto mesh = Mesh::create(PlaneGeometry::create(40, 40), mat);
        mesh->position.z = z;
        scene->add(mesh);
    };
    wall(Color(0xff0000), -30.f);  // in front, drawn first
    wall(Color(0x00ff00), -30.05f);// 5 cm behind it

    for (const unsigned int samples : {0u, 4u}) {
        GLRenderer renderer(glCanvas());
        renderer.outputColorSpace = ColorSpace::NoColorSpace;
        renderer.setClearColor(Color(0x000000));

        RenderTarget::Options options;// a depth buffer, no stencil, no depth texture
        options.samples = samples;
        auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, options);
        renderer.setRenderTarget(target.get());
        renderer.render(*scene, *camera);

        const auto centre = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
        renderer.setRenderTarget(nullptr);

        INFO("samples=" << samples << ": expected the red wall in front, got " << centre.r << "," << centre.g << "," << centre.b);
        CHECK(centre.r > 200.0);
        CHECK(centre.g < 50.0);
    }
}

// A multisampled target with a depth texture resolves its depth into that
// texture with a blit, and a depth blit is legal only between equal formats:
// the renderbuffer drawn into must match the texture. When they differ, GL
// rejects the whole resolve, colour included, and the target comes out black.
TEST_CASE("GL: a multisampled render target with a default depth texture resolves") {
    auto camera = PerspectiveCamera::create(30, 1.0f, 0.1f, 100);

    auto scene = Scene::create();
    auto mat = MeshBasicMaterial::create();
    mat->color = Color(0xff0000);
    auto mesh = Mesh::create(PlaneGeometry::create(40, 40), mat);
    mesh->position.z = -30;
    scene->add(mesh);

    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::NoColorSpace;
    renderer.setClearColor(Color(0x000000));

    RenderTarget::Options options;
    options.samples = 4;
    options.depthTexture = DepthTexture::create();// of the default type
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, options);
    renderer.setRenderTarget(target.get());
    renderer.render(*scene, *camera);

    const auto centre = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
    renderer.setRenderTarget(nullptr);

    INFO("expected the red wall, got " << centre.r << "," << centre.g << "," << centre.b);
    CHECK(centre.r > 200.0);
}

TEST_CASE("GL: object position affects which pixels are lit") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto makeScene = [](float xPos) {
        auto scene = Scene::create();
        auto geometry = BoxGeometry::create(1, 1, 1);
        auto material = MeshBasicMaterial::create();
        material->color = Color(0xffffff);
        auto mesh = Mesh::create(geometry, material);
        mesh->position.x = xPos;
        scene->add(mesh);
        return scene;
    };

    auto glLeft = renderWithGL(*makeScene(-2.0f), *camera, Color(0x000000));
    auto glRight = renderWithGL(*makeScene(2.0f), *camera, Color(0x000000));

    auto avgXPosition = [](const std::vector<unsigned char>& pixels, int width, int height) {
        double sumX = 0;
        int count = 0;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int i = (y * width + x) * 3;
                if (pixels[i] > 10 || pixels[i + 1] > 10 || pixels[i + 2] > 10) {
                    sumX += x;
                    count++;
                }
            }
        }
        return count > 0 ? sumX / count : 0.0;
    };

    double center = RT_WIDTH / 2.0;
    CHECK(avgXPosition(glLeft, RT_WIDTH, RT_HEIGHT) < center);
    CHECK(avgXPosition(glRight, RT_WIDTH, RT_HEIGHT) > center);
}


// =============================================================================
// Section 2: material coverage
// =============================================================================

TEST_CASE("GL: MeshToonMaterial renders with stepped shading") {
    auto scene = Scene::create();
    auto ambient = AmbientLight::create(Color(0x404040));
    scene->add(ambient);
    auto dirLight = DirectionalLight::create(Color(0xffffff), 1.0f);
    dirLight->position.set(0, 0, 1);
    scene->add(dirLight);

    auto geometry = SphereGeometry::create(1.0f, 32, 16);
    auto material = MeshToonMaterial::create();
    material->color = Color(0x88aaff);
    auto mesh = Mesh::create(geometry, material);
    scene->add(mesh);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > PIXEL_COUNT / 8);

    auto avg = averageColor(pixels);
    CHECK(avg.b > avg.r);
}

TEST_CASE("GL: MeshNormalMaterial shows surface normals as colors") {
    auto scene = Scene::create();
    auto geometry = SphereGeometry::create(1.0f, 32, 16);
    auto material = MeshNormalMaterial::create();
    auto mesh = Mesh::create(geometry, material);
    scene->add(mesh);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > PIXEL_COUNT / 8);

    // Normal material should produce varied colors (R, G, B all present)
    auto avg = averageColor(pixels);
    CHECK(avg.r > 5.0);
    CHECK(avg.g > 5.0);
    CHECK(avg.b > 5.0);
}

TEST_CASE("GL: MeshDepthMaterial varies brightness with distance") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto makeScene = [](float zPos) {
        auto scene = Scene::create();
        auto geometry = SphereGeometry::create(0.5f, 16, 8);
        auto material = MeshDepthMaterial::create();
        auto mesh = Mesh::create(geometry, material);
        mesh->position.z = zPos;
        scene->add(mesh);
        return scene;
    };

    auto nearPixels = renderWithGL(*makeScene(3.0f), *camera, Color(0x000000));
    auto farPixels = renderWithGL(*makeScene(-5.0f), *camera, Color(0x000000));
    REQUIRE(nearPixels.size() == DATA_SIZE);
    REQUIRE(farPixels.size() == DATA_SIZE);

    // Near object should be brighter (or at least different) than far object
    double nearBright = avgBrightness(nearPixels);
    double farBright = avgBrightness(farPixels);
    CHECK(nearBright != farBright);
}

TEST_CASE("GL: vertex colors tint geometry") {
    auto scene = Scene::create();
    auto geometry = SphereGeometry::create(1.0f, 16, 8);

    // Set all vertex colors to red
    auto posCount = geometry->getAttribute<float>("position")->count();
    std::vector<float> colors(posCount * 3);
    for (size_t i = 0; i < posCount; i++) {
        colors[i * 3 + 0] = 1.0f; // R
        colors[i * 3 + 1] = 0.0f; // G
        colors[i * 3 + 2] = 0.0f; // B
    }
    geometry->setAttribute("color", FloatBufferAttribute::create(colors, 3));

    auto material = MeshBasicMaterial::create();
    material->vertexColors = true;
    auto mesh = Mesh::create(geometry, material);
    scene->add(mesh);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > PIXEL_COUNT / 8);

    auto avg = averageColor(pixels);
    // Red vertex colors should produce red-dominant output
    CHECK(avg.r > avg.g);
    CHECK(avg.r > avg.b);
}


// =============================================================================
// Section 7: GL-only — Object types (Line, LineSegments, Points, Sprite)
// =============================================================================

TEST_CASE("GL: Line renders visible edges") {
    auto scene = Scene::create();

    auto geometry = BufferGeometry::create();
    std::vector<float> positions = {
        -1.0f, -1.0f, 0.0f,
         1.0f, -1.0f, 0.0f,
         1.0f,  1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f
    };
    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));

    auto material = LineBasicMaterial::create();
    material->color = Color(0xffffff);
    auto line = Line::create(geometry, material);
    scene->add(line);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > 0);
}

TEST_CASE("GL: LineSegments renders discrete segments") {
    auto scene = Scene::create();

    auto geometry = BufferGeometry::create();
    std::vector<float> positions = {
        -1.0f, 0.0f, 0.0f,   1.0f, 0.0f, 0.0f,  // segment 1
         0.0f, -1.0f, 0.0f,  0.0f, 1.0f, 0.0f    // segment 2
    };
    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));

    auto material = LineBasicMaterial::create();
    material->color = Color(0x00ff00);
    auto lineSegments = LineSegments::create(geometry, material);
    scene->add(lineSegments);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > 0);

    auto avg = averageColor(pixels);
    CHECK(avg.g > avg.r);
}

TEST_CASE("GL: Points renders visible dots") {
    auto scene = Scene::create();

    auto geometry = BufferGeometry::create();
    std::vector<float> positions = {
         0.0f,  0.0f, 0.0f,
         0.5f,  0.5f, 0.0f,
        -0.5f, -0.5f, 0.0f,
         0.5f, -0.5f, 0.0f,
        -0.5f,  0.5f, 0.0f
    };
    geometry->setAttribute("position", FloatBufferAttribute::create(positions, 3));

    auto material = PointsMaterial::create();
    material->color = Color(0xff0000);
    material->size = 10.0f;
    auto points = Points::create(geometry, material);
    scene->add(points);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > 0);
}

TEST_CASE("GL: Sprite renders as billboard") {
    auto scene = Scene::create();

    auto material = SpriteMaterial::create();
    material->color = Color(0xff8800);
    auto sprite = Sprite::create(material);
    sprite->scale.set(2, 2, 1);
    scene->add(sprite);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    int nonBlack = countNonBlack(pixels);
    CHECK(nonBlack > 0);

    auto avg = averageColor(pixels);
    CHECK(avg.r > avg.b);
}


// =============================================================================
// Section 8: GL-only — InstancedMesh
// =============================================================================

TEST_CASE("GL: InstancedMesh renders multiple instances") {
    auto geometry = BoxGeometry::create(0.5f, 0.5f, 0.5f);
    auto material = MeshBasicMaterial::create();
    material->color = Color(0xffffff);

    auto instanced = InstancedMesh::create(geometry, material, 4);

    Matrix4 m;
    m.makeTranslation(-1.5f, 0, 0);
    instanced->setMatrixAt(0, m);
    m.makeTranslation(-0.5f, 0, 0);
    instanced->setMatrixAt(1, m);
    m.makeTranslation(0.5f, 0, 0);
    instanced->setMatrixAt(2, m);
    m.makeTranslation(1.5f, 0, 0);
    instanced->setMatrixAt(3, m);
    instanced->instanceMatrix()->needsUpdate();

    auto scene = Scene::create();
    scene->add(instanced);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    // Use dedicated renderer to avoid sharing state
    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0x000000));
    auto target = GLRenderTarget::create(RT_WIDTH, RT_HEIGHT, GLRenderTarget::Options{});
    renderer.setRenderTarget(target.get());
    renderer.render(*scene, *camera);
    auto pixels = renderer.readRGBPixels();
    renderer.setRenderTarget(nullptr);
    renderer.dispose();

    REQUIRE(pixels.size() == DATA_SIZE);
    int instancedNonBlack = countNonBlack(pixels);

    // Instanced mesh with 4 spread-out instances should produce non-trivial output
    CHECK(instancedNonBlack > 0);
}


// =============================================================================
// Section 9: GL-only — Fog
// =============================================================================

TEST_CASE("GL: Fog attenuates distant objects") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto makeScene = [](float objZ, bool useFog) {
        auto scene = Scene::create();
        if (useFog) {
            scene->fog = Fog(Color(0x000000), 1.0f, 10.0f);
        }
        auto geometry = BoxGeometry::create(2, 2, 2);
        auto material = MeshBasicMaterial::create();
        material->color = Color(0xffffff);
        auto mesh = Mesh::create(geometry, material);
        mesh->position.z = objZ;
        scene->add(mesh);
        return scene;
    };

    // Near object with fog vs far object with fog
    auto nearFogPixels = renderWithGL(*makeScene(3.0f, true), *camera, Color(0x000000));
    auto farFogPixels = renderWithGL(*makeScene(-3.0f, true), *camera, Color(0x000000));

    double nearBright = avgBrightness(nearFogPixels);
    double farBright = avgBrightness(farFogPixels);

    // Near object should be brighter than far object due to fog
    CHECK(nearBright > farBright);
}

TEST_CASE("GL: FogExp2 attenuates distant objects") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto makeScene = [](float objZ) {
        auto scene = Scene::create();
        scene->fog = FogExp2(Color(0x000000), 0.15f);
        auto geometry = BoxGeometry::create(2, 2, 2);
        auto material = MeshBasicMaterial::create();
        material->color = Color(0xffffff);
        auto mesh = Mesh::create(geometry, material);
        mesh->position.z = objZ;
        scene->add(mesh);
        return scene;
    };

    auto nearPixels = renderWithGL(*makeScene(3.0f), *camera, Color(0x000000));
    auto farPixels = renderWithGL(*makeScene(-3.0f), *camera, Color(0x000000));

    double nearBright = avgBrightness(nearPixels);
    double farBright = avgBrightness(farPixels);

    CHECK(nearBright > farBright);
}


// =============================================================================
// Section 10: GL-only — OrthographicCamera
// =============================================================================

TEST_CASE("GL: OrthographicCamera renders without perspective distortion") {
    auto camera = OrthographicCamera::create(-2, 2, 2, -2, 0.1f, 100);
    camera->position.z = 5;

    // Two boxes at different depths but same XY size — they should cover
    // roughly the same area (no perspective shrinkage)
    auto makeScene = [](float zPos) {
        auto scene = Scene::create();
        auto geometry = BoxGeometry::create(1.5f, 1.5f, 0.1f);
        auto material = MeshBasicMaterial::create();
        material->color = Color(0xffffff);
        auto mesh = Mesh::create(geometry, material);
        mesh->position.z = zPos;
        scene->add(mesh);
        return scene;
    };

    auto nearPixels = renderWithGL(*makeScene(3.0f), *camera, Color(0x000000));
    auto farPixels = renderWithGL(*makeScene(-3.0f), *camera, Color(0x000000));

    int nearNonBlack = countNonBlack(nearPixels);
    int farNonBlack = countNonBlack(farPixels);

    // With ortho camera, both should have similar coverage
    CHECK(nearNonBlack > PIXEL_COUNT / 8);
    CHECK(farNonBlack > PIXEL_COUNT / 8);

    double ratio = static_cast<double>(std::min(nearNonBlack, farNonBlack)) /
                   std::max(nearNonBlack, farNonBlack);
    CHECK(ratio > 0.8);
}


// =============================================================================
// Section 11: GL-only — Scene features (hierarchy, scissor)
// =============================================================================

TEST_CASE("GL: object hierarchy applies parent transform") {
    auto scene = Scene::create();

    // Parent group rotated 90 degrees around Z
    auto parent = Group::create();
    parent->rotation.z = math::PI / 2;
    scene->add(parent);

    // Child offset to the right — after parent rotation, it should appear at top
    auto geometry = BoxGeometry::create(1, 1, 1);
    auto material = MeshBasicMaterial::create();
    material->color = Color(0xffffff);
    auto child = Mesh::create(geometry, material);
    child->position.x = 2.0f; // Right
    parent->add(child);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    auto pixels = renderWithGL(*scene, *camera, Color(0x000000));
    REQUIRE(pixels.size() == DATA_SIZE);

    // The parent's 90° Z rotation moves the child from x=2 to y=2: centred
    // horizontally, above the middle of the frame. GL reads back bottom-to-top,
    // so "above" is the high rows. Without the parent it would sit to the right
    // on the middle row.
    double sumX = 0, sumY = 0;
    int count = 0;
    for (int y = 0; y < RT_HEIGHT; y++) {
        for (int x = 0; x < RT_WIDTH; x++) {
            if (pixels[(y * RT_WIDTH + x) * 3] > 10) {
                sumX += x;
                sumY += y;
                count++;
            }
        }
    }
    REQUIRE(count > 0);

    CHECK(std::abs(sumX / count - (RT_WIDTH - 1) / 2.0) < 1.0);
    CHECK(sumY / count > RT_HEIGHT * 0.65);
}

TEST_CASE("GL: setScissorTest confines the render to the scissor box") {
    GLRenderer renderer(glCanvas());

    auto scene = Scene::create();
    auto geometry = BoxGeometry::create(2, 2, 2);
    auto material = MeshBasicMaterial::create();
    material->color = Color(0xffffff);
    auto mesh = Mesh::create(geometry, material);
    scene->add(mesh);

    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto target = GLRenderTarget::create(RT_WIDTH, RT_HEIGHT, GLRenderTarget::Options{});
    renderer.setRenderTarget(target.get());

    // Paint the whole target first, so the half the scissor protects has a
    // colour of its own.
    renderer.setClearColor(Color(0xff0000));
    renderer.clear();

    // The left half gets the render: its clear colour and the white box, which
    // reaches across the middle of the target.
    renderer.setClearColor(Color(0x000000));
    renderer.setScissorTest(true);
    renderer.setScissor(0, 0, RT_WIDTH / 2, RT_HEIGHT);
    renderer.render(*scene, *camera);

    auto pixels = renderer.readRGBPixels();
    REQUIRE(pixels.size() == DATA_SIZE);

    const auto rgbAt = [&](int x, int y) {
        const int i = (y * RT_WIDTH + x) * 3;
        return std::array<int, 3>{pixels[i], pixels[i + 1], pixels[i + 2]};
    };

    int outside = 0;
    for (int y = 0; y < RT_HEIGHT; y++) {
        for (int x = RT_WIDTH / 2; x < RT_WIDTH; x++) {
            if (rgbAt(x, y) != std::array<int, 3>{255, 0, 0}) outside++;
        }
    }
    CHECK(outside == 0);

    CHECK(rgbAt(RT_WIDTH / 2 - 2, RT_HEIGHT / 2) == std::array<int, 3>{255, 255, 255});
    CHECK(rgbAt(1, RT_HEIGHT / 2) == std::array<int, 3>{0, 0, 0});

    renderer.setScissorTest(false);
    renderer.setRenderTarget(nullptr);
    renderer.dispose();
}

TEST_CASE("GL: drawing the interface leaves the window's scissor test on") {
    // A split screen with an interface over it (multiple_scenes): renderUi
    // turns the scissor test off for itself, and has to turn it back to what
    // setScissorTest said for the window. It turned it off for good, so from
    // the second frame each half was cleared over the whole window.
    GLRenderer renderer(glCanvas());
    renderer.setRenderTarget(nullptr);

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    renderer.setClearColor(Color(0xff0000));
    renderer.clear();

    renderer.setScissorTest(true);
    renderer.setScissor(0, 0, RT_WIDTH / 2, RT_HEIGHT);
    renderer.renderUi(ui::DrawList{});
    renderer.render(*scene, *camera);// its background clears the scissor box only

    const auto pixels = renderer.readRGBPixels();
    REQUIRE(pixels.size() == DATA_SIZE);
    const auto redAt = [&](int x, int y) { return static_cast<int>(pixels[(y * RT_WIDTH + x) * 3]); };
    CHECK(redAt(RT_WIDTH / 4, RT_HEIGHT / 2) < 10);     // the scene's half
    CHECK(redAt(RT_WIDTH * 3 / 4, RT_HEIGHT / 2) > 245);// left alone

    renderer.setScissorTest(false);
    renderer.dispose();
}


TEST_CASE("GL: a screen-space sprite is placed in pixels of the viewport it is drawn into") {
    GLRenderer renderer(glCanvas());

    auto material = SpriteMaterial::create();
    material->color = Color(0xff0000);
    auto sprite = Sprite::create(material);
    sprite->screenSpace = true;
    sprite->screenAnchor.set(0.f, 1.f);// 10 px in from the pane's top-left
    sprite->position.set(10.f, -10.f, 0.f);
    sprite->scale.set(8.f, 8.f, 1.f);
    auto scene = Scene::create();
    scene->add(sprite);

    auto camera = OrthographicCamera::create(-1.f, 1.f, 1.f, -1.f, 0.1f, 10.f);
    camera->position.z = 1.f;

    // The bottom-right quadrant as a pane.
    renderer.setClearColor(Color(0x000000));
    renderer.setScissorTest(true);
    renderer.setViewport(RT_WIDTH / 2, 0, RT_WIDTH / 2, RT_HEIGHT / 2);
    renderer.setScissor(RT_WIDTH / 2, 0, RT_WIDTH / 2, RT_HEIGHT / 2);
    renderer.render(*scene, *camera);

    const auto pixels = renderer.readRGBPixels();
    REQUIRE(pixels.size() == DATA_SIZE);
    const auto red = [&](int x, int y) { return pixels[(y * RT_WIDTH + x) * 3] > 200; };// rows from the bottom

    const int cx = RT_WIDTH / 2 + 10, cy = RT_HEIGHT / 2 - 10;
    CHECK(red(cx, cy));
    CHECK(red(cx + 3, cy + 3));// 8 px wide and high, not scaled to the pane
    CHECK(red(cx - 3, cy - 3));
    CHECK_FALSE(red(cx + 6, cy));

    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, RT_WIDTH, RT_HEIGHT);
    renderer.dispose();
}

TEST_CASE("GL: a screen-space sprite shows its own colour, and renderOrder says which is on top") {
    GLRenderer renderer(glCanvas());

    const auto square = [](const Color& color, int order) {
        auto material = SpriteMaterial::create();
        material->color = color;
        auto sprite = Sprite::create(material);
        sprite->screenSpace = true;
        sprite->screenAnchor.set(0.5f, 0.5f);
        sprite->scale.set(8.f, 8.f, 1.f);
        sprite->renderOrder = order;
        return sprite;
    };
    auto scene = Scene::create();
    scene->add(square(Color(0xff8040), 2));
    scene->add(square(Color(0x0000ff), 1));
    scene->fog = FogExp2(Color(0x00ff00), 5.f);

    auto camera = OrthographicCamera::create(-1.f, 1.f, 1.f, -1.f, 0.1f, 10.f);
    camera->position.z = 1.f;

    // The overlay is no part of the scene's light.
    renderer.setClearColor(Color(0x000000));
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = 0.4f;
    renderer.render(*scene, *camera);
    const auto px = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
    CHECK(std::abs(px.r - 0xff) <= 1);
    CHECK(std::abs(px.g - 0x80) <= 1);
    CHECK(std::abs(px.b - 0x40) <= 1);

    renderer.toneMapping = ToneMapping::None;
    renderer.toneMappingExposure = 1.f;
    renderer.dispose();
}

TEST_CASE("GL: a pass with an override material leaves screen-space sprites out") {
    GLRenderer renderer(glCanvas());

    auto material = SpriteMaterial::create();
    material->color = Color(0xff0000);
    auto sprite = Sprite::create(material);
    sprite->screenSpace = true;
    sprite->screenAnchor.set(0.5f, 0.5f);
    sprite->scale.set(8.f, 8.f, 1.f);
    auto scene = Scene::create();
    scene->add(sprite);

    auto camera = OrthographicCamera::create(-1.f, 1.f, 1.f, -1.f, 0.1f, 10.f);
    camera->position.z = 1.f;

    renderer.setClearColor(Color(0x000000));
    const auto centreIsRed = [&] {
        renderer.render(*scene, *camera);
        return centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT).r > 200;
    };

    CHECK(centreIsRed());

    // A depth or normal pre-pass: one material for everything, no overlay.
    scene->overrideMaterial = MeshBasicMaterial::create();
    CHECK_FALSE(centreIsRed());

    renderer.dispose();
}

TEST_CASE("GL: a throw while a double-sided transparent material draws leaves it double-sided") {
    GLRenderer renderer(glCanvas());

    // Its back faces draw first, so its first program build fails while the
    // renderer has the material set to back faces only.
    auto material = MeshBasicMaterial::create();
    material->color = Color(0xff0000);
    material->transparent = true;
    material->side = Side::Double;
    bool armed = true;
    material->onBeforeCompile = [&](auto&) {
        if (armed) {
            armed = false;
            throw std::runtime_error("program build failed");
        }
    };
    auto scene = Scene::create();
    scene->add(Mesh::create(PlaneGeometry::create(2, 2), material));

    auto camera = OrthographicCamera::create(-1.f, 1.f, 1.f, -1.f, 0.1f, 10.f);
    camera->position.z = 1.f;

    renderer.setClearColor(Color(0x000000));
    CHECK_THROWS(renderer.render(*scene, *camera));
    CHECK_FALSE(armed);
    CHECK(material->side == Side::Double);

    // The next frame draws it, its front face towards the camera.
    renderer.render(*scene, *camera);
    CHECK(centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT).r > 200);

    renderer.dispose();
}

// =============================================================================
// Section 12: GL-only — Multiple lights combined
// =============================================================================

TEST_CASE("GL: combined ambient + directional + point lights are brighter than single light") {
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 3;

    auto makeSingleLightScene = [] {
        auto scene = Scene::create();
        auto dirLight = DirectionalLight::create(Color(0xffffff), 0.5f);
        dirLight->position.set(0, 0, 1);
        scene->add(dirLight);
        auto geometry = SphereGeometry::create(1.0f, 32, 16);
        auto material = MeshLambertMaterial::create();
        material->color = Color(0xcccccc);
        scene->add(Mesh::create(geometry, material));
        return scene;
    };

    auto makeMultiLightScene = [] {
        auto scene = Scene::create();
        auto ambient = AmbientLight::create(Color(0x404040));
        scene->add(ambient);
        auto dirLight = DirectionalLight::create(Color(0xffffff), 0.5f);
        dirLight->position.set(0, 0, 1);
        scene->add(dirLight);
        auto pointLight = PointLight::create(Color(0xffffff), 1.0f);
        pointLight->position.set(2, 2, 2);
        scene->add(pointLight);
        auto geometry = SphereGeometry::create(1.0f, 32, 16);
        auto material = MeshLambertMaterial::create();
        material->color = Color(0xcccccc);
        scene->add(Mesh::create(geometry, material));
        return scene;
    };

    Color clearColor(0x000000);
    auto singlePixels = renderWithGL(*makeSingleLightScene(), *camera, clearColor);
    auto multiPixels = renderWithGL(*makeMultiLightScene(), *camera, clearColor);

    double singleBright = avgBrightness(singlePixels);
    double multiBright = avgBrightness(multiPixels);

    CHECK(multiBright > singleBright);

}


// =============================================================================
// Section 14: Cross-renderer — Extended material parity
// =============================================================================



// =============================================================================
// Section 15: Render-target output colour space
// =============================================================================

// A shader drawing into a render target must encode into *that* target's colour
// space, not the renderer's display one. Getting this wrong is invisible in a
// single pass and wrong in every chain: the display encode lands in the target,
// and whatever samples it — a transmission pass, a mirror, a post-processing
// composer — encodes a second time.
//
// Unlit plate of linear 0.5 into a default (linear) target: the readback is 128.
// The renderer's own output space is sRGB here, which would land at 188.
TEST_CASE("GL: rendering into a render target does not apply the display encode") {

    auto scene = Scene::create();
    scene->background = Color(0, 0, 0);

    auto mat = MeshBasicMaterial::create();
    mat->color = Color(0.5f, 0.5f, 0.5f);
    scene->add(Mesh::create(PlaneGeometry::create(4, 4), mat));

    auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10.f);
    camera->position.set(0, 0, 2);
    camera->lookAt(Vector3{0, 0, 0});

    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::sRGB;
    renderer.setClearColor(Color(0, 0, 0));

    RenderTarget::Options options;
    options.minFilter = Filter::Linear;
    options.magFilter = Filter::Linear;
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, options);

    renderer.setRenderTarget(target.get());
    renderer.render(*scene, *camera);
    const auto offscreen = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);

    // Same scene to the screen, where the display encode *is* wanted.
    renderer.setRenderTarget(nullptr);
    renderer.render(*scene, *camera);
    const auto onscreen = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);

    INFO("offscreen " << offscreen.r << " (expect ~128 linear), onscreen " << onscreen.r << " (expect ~188 sRGB)");
    CHECK(std::abs(offscreen.r - 128.0) < 3.0);
    CHECK(std::abs(onscreen.r - 188.0) < 3.0);
}

// A target that asks for sRGB gets it: the encoding follows the target's own
// texture, so an sRGB-tagged target is encoded and a linear one is not.
TEST_CASE("GL: an sRGB-tagged render target is encoded") {

    auto scene = Scene::create();
    scene->background = Color(0, 0, 0);

    auto mat = MeshBasicMaterial::create();
    mat->color = Color(0.5f, 0.5f, 0.5f);
    scene->add(Mesh::create(PlaneGeometry::create(4, 4), mat));

    auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10.f);
    camera->position.set(0, 0, 2);
    camera->lookAt(Vector3{0, 0, 0});

    GLRenderer renderer(glCanvas());
    renderer.outputColorSpace = ColorSpace::NoColorSpace;// screen is linear here
    renderer.setClearColor(Color(0, 0, 0));

    RenderTarget::Options options;
    options.minFilter = Filter::Linear;
    options.magFilter = Filter::Linear;
    options.encoding = ColorSpace::sRGB;
    auto target = RenderTarget::create(RT_WIDTH, RT_HEIGHT, options);

    renderer.setRenderTarget(target.get());
    renderer.render(*scene, *camera);
    const auto offscreen = centerPixel(renderer.readRGBPixels(), RT_WIDTH, RT_HEIGHT);
    renderer.setRenderTarget(nullptr);

    INFO("sRGB target: " << offscreen.r << " (expect ~188)");
    CHECK(std::abs(offscreen.r - 188.0) < 3.0);
}

TEST_CASE("GL: a geometry and material that outlive one renderer are released by the next") {

    // A renderer's teardown disposes every geometry and material it knows.
    // dispose() used to fire only on its first call, so the next renderer to
    // draw them was never told when they died: its geometry count stayed up,
    // and its own teardown disposed a material that no longer existed.
    auto geometry = BoxGeometry::create();
    auto material = MeshBasicMaterial::create();
    auto mesh = Mesh::create(geometry, material);

    auto scene = Scene::create();
    scene->add(mesh);
    auto camera = PerspectiveCamera::create(75, 1.0f, 0.1f, 100);
    camera->position.z = 5;

    {
        GLRenderer first(glCanvas());
        first.render(*scene, *camera);
    }

    GLRenderer second(glCanvas());
    second.render(*scene, *camera);
    const auto held = second.info().memory.geometries;
    REQUIRE(held > 0);

    scene->remove(*mesh);
    mesh.reset();
    geometry.reset();// ~BufferGeometry dispatches "dispose"
    material.reset();

    INFO("geometries held before: " << held << ", after: " << second.info().memory.geometries);
    CHECK(second.info().memory.geometries == held - 1);

    REQUIRE_NOTHROW(second.render(*scene, *camera));
}
