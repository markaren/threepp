// Two windows in one process, one scene: a Vulkan window and an OpenGL window.
//
// The Vulkan window shows the scene. The OpenGL window shows it from above, with
// the Vulkan camera's view drawn in. Close either window to quit.
//
// Controls (Vulkan window): drag to orbit, scroll to zoom.
//
// What two windows take:
//   - a Canvas and a renderer for each;
//   - animateOnce() on each canvas in turn, since animate() stays with one;
//   - vsync on at most one of them, since both present from the same thread;
//   - the Vulkan window first: on Linux with NVIDIA's driver the other order can
//     abort at exit.
// The OpenGL context stays current because Vulkan never touches it. Two OpenGL
// windows would need glfwMakeContextCurrent before each one's GL calls.

#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/threepp.hpp"

using namespace threepp;

int main() {

    Canvas vkCanvas(Canvas::Parameters().title("Vulkan").size(960, 720).position(40, 60));
    VulkanRenderer vkRenderer(vkCanvas);

    Canvas glCanvas(Canvas::Parameters().title("OpenGL (top down)").size(640, 640).position(1020, 60).vsync(false));
    GLRenderer glRenderer(glCanvas);

    Scene scene;
    scene.background = Color(0x6f8fb0);

    auto ground = Mesh::create(PlaneGeometry::create(12, 12),
                               MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x808078))));
    ground->rotation.x = -math::PI / 2;
    scene.add(ground);

    auto box = Mesh::create(BoxGeometry::create(1.4f, 1.4f, 1.4f),
                            MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0xc8502d))));
    box->position.set(-2, 0.7f, 0);
    scene.add(box);

    auto sphere = Mesh::create(SphereGeometry::create(0.8f, 48, 32),
                               MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x3c8c50))));
    sphere->position.set(2, 0.8f, -1);
    scene.add(sphere);

    auto knot = Mesh::create(TorusKnotGeometry::create(0.6f, 0.2f, 128, 24),
                             MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0xd8b040))));
    knot->position.set(0, 1.2f, -2.5f);
    scene.add(knot);

    auto sun = DirectionalLight::create(0xffffff, 2.f);
    sun->position.set(4, 8, 3);
    scene.add(sun);
    scene.add(HemisphereLight::create(0xbfd4ff, 0x504838));

    PerspectiveCamera camera(50, vkCanvas.aspect(), 0.1f, 100);
    camera.position.set(0, 3.5f, 7);

    OrbitControls controls(camera, vkCanvas);
    controls.target.set(0, 0.7f, 0);
    controls.update();

    OrthographicCamera mapCamera(-8, 8, 8, -8, 0.1f, 50);
    mapCamera.position.set(0, 20, 0);
    mapCamera.up.set(0, 0, -1);
    mapCamera.lookAt(0, 0, 0);

    // A short-range copy of the Vulkan camera, so that its frustum fits in the map.
    PerspectiveCamera mapFrustum(50, vkCanvas.aspect(), 0.3f, 3);
    auto frustumLines = CameraHelper::create(mapFrustum);
    scene.add(frustumLines);

    vkCanvas.onWindowResize([&](WindowSize size) {
        camera.aspect = mapFrustum.aspect = size.aspect();
        camera.updateProjectionMatrix();
        mapFrustum.updateProjectionMatrix();
        vkRenderer.setSize(size);
    });

    glCanvas.onWindowResize([&](WindowSize size) {
        mapCamera.left = -8 * size.aspect();
        mapCamera.right = 8 * size.aspect();
        mapCamera.updateProjectionMatrix();
        glRenderer.setSize(size);
    });

    Clock clock;
    while (vkCanvas.isOpen() && glCanvas.isOpen()) {

        const float t = clock.getElapsedTime();
        box->rotation.y = t;
        knot->rotation.y = t * 1.5f;

        vkCanvas.animateOnce([&] {
            frustumLines->visible = false;// only the map shows the camera
            vkRenderer.render(scene, camera);
        });

        glCanvas.animateOnce([&] {
            mapFrustum.position.copy(camera.position);
            mapFrustum.quaternion.copy(camera.quaternion);
            mapFrustum.updateMatrixWorld();
            frustumLines->update();
            frustumLines->visible = true;
            glRenderer.render(scene, mapCamera);
        });
    }
}
