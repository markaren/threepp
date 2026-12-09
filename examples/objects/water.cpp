
#include "renderer_factory.hpp"

#include "threepp/objects/Water.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/threepp.hpp"

#include "threepp/extras/imgui/RendererSettings.hpp"
#include <cmath>

using namespace threepp;

int main() {

    Canvas canvas(Canvas::Parameters().title("Water").antialiasing(4));
    auto renderer = GLRenderer(canvas);
    renderer.checkShaderErrors = true;
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = 0.5f;

    auto scene = Scene::create();
    auto camera = PerspectiveCamera::create(55, canvas.aspect(), 1, 20000);
    camera->position.set(-12, 11, 42);

    OrbitControls controls{*camera, canvas};
    controls.maxPolarAngle = math::PI * 0.48f;
    controls.target.set(0, 2, 0);
    controls.minDistance = 10;
    controls.maxDistance = 300;
    controls.update();

    auto light = DirectionalLight::create(0xffffff);
    scene->add(light);

    const auto sphereGeometry = SphereGeometry::create(3);
    const auto sphereMaterial = MeshBasicMaterial::create();
    sphereMaterial->color.setHex(0x0000ff);
    sphereMaterial->wireframe = true;
    auto sphere = Mesh::create(sphereGeometry, sphereMaterial);
    scene->add(sphere);

    Water::Options opt;
    opt.textureHeight = 512;
    opt.textureWidth = 512;
    opt.windSpeed = 8.f;
    opt.sunDirection = light->position.clone().normalize();
    opt.sunColor = light->color;
    opt.waterColor = 0x00323c;
    opt.visibility = 8.f;// the buoy shows under the surface as far as this
    opt.fog = scene->fog.has_value();

    auto water = Water::create(Water::seaGeometry(), opt);
    water->rotateX(math::degToRad(-90));
    scene->add(water);

    auto sky = Sky::create();
    sky->scale.setScalar(10000);
    auto& shaderUniforms = sky->materialAs<ShaderMaterial>()->uniforms;
    shaderUniforms.at("turbidity").value<float>() = 10;
    shaderUniforms.at("rayleigh").value<float>() = 1;
    shaderUniforms.at("mieCoefficient").value<float>() = 0.005;
    shaderUniforms.at("mieDirectionalG").value<float>() = 0.8;
    scene->add(sky);

    float elevation = 2;
    float azimuth = 180;

    auto computeSunPosition = [&] {
        float phi = math::degToRad(90 - elevation);
        float theta = math::degToRad(azimuth);

        light->position.setFromSphericalCoords(1, phi, theta);
        shaderUniforms.at("sunPosition").value<Vector3>().copy(light->position);
    };
    computeSunPosition();

    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer.setSize(size);
    });

    auto& waterUniforms = water->materialAs<ShaderMaterial>()->uniforms;

    RendererSettingsUi ui(canvas, renderer, [&] {
        ImGui::SliderFloat("wind speed", &waterUniforms.at("windSpeed").value<float>(), 0, 18);
        ImGui::SliderFloat("wind direction", &waterUniforms.at("windDirection").value<float>(), -math::PI, math::PI);
        ImGui::SliderFloat("choppiness", &waterUniforms.at("choppiness").value<float>(), 0, 1);
        ImGui::SliderFloat("visibility", &waterUniforms.at("visibility").value<float>(), 0, 60);
        ImGui::SliderFloat("turbidity", &shaderUniforms.at("turbidity").value<float>(), 0, 20);
        ImGui::SliderFloat("rayleigh", &shaderUniforms.at("rayleigh").value<float>(), 0, 4);
        ImGui::SliderFloat("mieCoefficient", &shaderUniforms.at("mieCoefficient").value<float>(), 0, 0.1);
        ImGui::SliderFloat("mieDirectionalG", &shaderUniforms.at("mieDirectionalG").value<float>(), 0, 1);
        if (ImGui::SliderFloat("elevation", &elevation, 0, 90)) {
            computeSunPosition();
        }
        if (ImGui::SliderFloat("azimuth", &azimuth, -180, 180)) {
            computeSunPosition();
        }
    }, "Controls");

    Clock clock;
    auto& timeUniform = waterUniforms.at("time");
    canvas.animate([&] {
        const auto t = clock.getElapsedTime();

        timeUniform.setValue(t);

        sphere->position.y = water->sampleHeight(0, 0) + 1;
        sphere->rotation.x = t * 0.05f;
        sphere->rotation.z = t * 0.051f;

        renderer.render(*scene, *camera);

        ui.render();
    });
}
