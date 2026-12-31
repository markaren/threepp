#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"
#include "threepp/ui/ui.hpp"

#include <cmath>
#include <functional>
#include <vector>

using namespace threepp;

namespace {

    auto createWireframe(const BufferGeometry& geometry) {
        auto line = LineSegments::create(WireframeGeometry::create(geometry));
        line->materialAs<LineBasicMaterial>()->color = Color::black;
        return line;
    }

    auto createMesh() {
        const auto geometry = BoxGeometry::create();
        const auto material = MeshBasicMaterial::create(MeshBasicMaterial::Params{}.side(Side::Double));
        auto mesh = Mesh::create(geometry, material);
        mesh->add(createWireframe(*geometry));
        return mesh;
    }

    void setGeometry(Mesh& mesh, const std::shared_ptr<BufferGeometry>& geometry) {
        mesh.setGeometry(geometry);
        mesh.children[0]->removeFromParent();
        mesh.add(createWireframe(*geometry));
    }

}// namespace

int main() {

    Canvas canvas("Geometries", {{"aa", 4}});
    auto renderer = createRenderer(canvas);

    const auto scene = Scene::create();
    scene->background = Color::blue;
    const auto camera = PerspectiveCamera::create(60, canvas.aspect(), 0.1f, 100);
    camera->position.z = 5;

    OrbitControls controls{*camera, canvas};

    const auto mesh = createMesh();
    scene->add(mesh);

    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer->setSize(size);
    });

    BoxGeometry::Params boxParams{};
    SphereGeometry::Params sphereParams{};
    CylinderGeometry::Params cylParams{};
    PlaneGeometry::Params planeParams{};

    int type = 0;
    bool paramsChanged = false;

    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Geometry");
    // One group of rows for each kind, of which the chosen one is shown.
    std::vector<ui::Fields*> kinds;
    panel.select("Type", type, {"Box", "Sphere", "Cylinder", "Plane"}).onChange([&](int chosen) {
        for (size_t i = 0; i < kinds.size(); ++i) kinds[i]->setVisible(static_cast<int>(i) == chosen);
        paramsChanged = true;
    });
    panel.separator();
    const auto kind = [&] {
        auto& rows = panel.body().add<ui::Fields>("div");
        rows.setStyle("gap: 6px");
        rows.onChange([&] { paramsChanged = true; });
        rows.setVisible(kinds.empty());
        kinds.push_back(&rows);
        return std::ref(rows);
    };
    // A count of segments is unsigned.
    const auto count = [](unsigned& n) {
        return ui::Binding<float>{[&n] { return static_cast<float>(n); }, [&n](const float& v) { n = static_cast<unsigned>(std::lround(v)); }};
    };

    ui::Fields& box = kind();
    box.slider("width", boxParams.width, 0.1f, 4);
    box.slider("height", boxParams.height, 0.1f, 4);
    box.slider("depth", boxParams.depth, 0.1f, 4);
    box.slider("widthSegments", count(boxParams.widthSegments), 1, 10, 1);
    box.slider("heightSegments", count(boxParams.heightSegments), 1, 10, 1);
    box.slider("depthSegments", count(boxParams.depthSegments), 1, 10, 1);

    ui::Fields& sphere = kind();
    sphere.slider("radius", sphereParams.radius, 0.1f, 2);
    sphere.slider("widthSegments", count(sphereParams.widthSegments), 2, 32, 1);
    sphere.slider("heightSegments", count(sphereParams.heightSegments), 2, 32, 1);
    sphere.slider("phiStart", sphereParams.phiStart, 0, math::TWO_PI);
    sphere.slider("phiLength", sphereParams.phiLength, 0, math::TWO_PI);
    sphere.slider("thetaStart", sphereParams.thetaStart, 0, math::TWO_PI);
    sphere.slider("thetaLength", sphereParams.thetaLength, 0, math::TWO_PI);

    ui::Fields& cylinder = kind();
    cylinder.slider("radiusTop", cylParams.radiusTop, 0.0f, 2);
    cylinder.slider("radiusBottom", cylParams.radiusBottom, 0.0f, 2);
    cylinder.slider("height", cylParams.height, 0.1f, 4);
    cylinder.slider("radialSegments", count(cylParams.radialSegments), 3, 32, 1);
    cylinder.slider("heightSegments", count(cylParams.heightSegments), 1, 16, 1);
    cylinder.checkbox("openEnded", cylParams.openEnded);
    cylinder.slider("thetaStart", cylParams.thetaStart, 0, math::TWO_PI);
    cylinder.slider("thetaLength", cylParams.thetaLength, 0, math::TWO_PI);

    ui::Fields& plane = kind();
    plane.slider("width", planeParams.width, 0.1f, 4);
    plane.slider("height", planeParams.height, 0.1f, 4);
    plane.slider("widthSegments", count(planeParams.widthSegments), 1, 10, 1);
    plane.slider("heightSegments", count(planeParams.heightSegments), 1, 10, 1);

    panel.body().add<ui::RendererSettings>(*renderer, *scene);

    Clock clock;
    canvas.animate([&] {
        const auto dt = clock.getDelta();

        mesh->rotation.y += 0.8f * dt;
        mesh->rotation.x += 0.5f * dt;

        renderer->render(*scene, *camera);
        ui.render(*renderer);

        if (paramsChanged) {
            paramsChanged = false;
            if (type == 0) {
                setGeometry(*mesh, BoxGeometry::create(boxParams));
            } else if (type == 1) {
                setGeometry(*mesh, SphereGeometry::create(sphereParams));
            } else if (type == 2) {
                setGeometry(*mesh, CylinderGeometry::create(cylParams));
            } else {
                setGeometry(*mesh, PlaneGeometry::create(planeParams));
            }
        }
    });
}