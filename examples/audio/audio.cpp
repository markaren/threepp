
#include "renderer_factory.hpp"

#include "threepp/threepp.hpp"

#include "threepp/audio/Audio.hpp"
#include "threepp/ui/ui.hpp"


using namespace threepp;

namespace {

    auto createSmiley() {

        Shape smileyShape;
        smileyShape.moveTo(80, 40)
                .absarc(40, 40, 40, 0, math::PI * 2, false);

        auto smileyEye1Path = std::make_shared<Path>();
        smileyEye1Path->moveTo(35, 20)
                .absellipse(25, 20, 10, 10, 0, math::PI * 2, true);

        auto smileyEye2Path = std::make_shared<Path>();
        smileyEye2Path->moveTo(65, 20)
                .absarc(55, 20, 10, 0, math::PI * 2, true);

        auto smileyMouthPath = std::make_shared<Path>();
        smileyMouthPath->moveTo(20, 40)
                .quadraticCurveTo(40, 60, 60, 40)
                .bezierCurveTo(70, 45, 70, 50, 60, 60)
                .quadraticCurveTo(40, 80, 20, 60)
                .quadraticCurveTo(5, 50, 20, 40);

        smileyShape.holes.emplace_back(smileyEye1Path);
        smileyShape.holes.emplace_back(smileyEye2Path);
        smileyShape.holes.emplace_back(smileyMouthPath);

        auto shapeGeometry = ShapeGeometry::create(smileyShape);
        shapeGeometry->center();
        shapeGeometry->scale(0.02f, 0.02f, 0.02f);

        auto material = MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color::orange).side(Side::Double));

        auto mesh = Mesh::create(shapeGeometry, material);
        mesh->rotateZ(math::PI);

        return mesh;
    }

}// namespace

int main() {
    Canvas canvas("Audio demo");
    auto renderer = createRenderer(canvas);

    Scene scene;

    PerspectiveCamera camera(50, canvas.aspect());
    camera.position.z = -5;

    AudioListener listener;
    PositionalAudio audio(listener, std::string(DATA_FOLDER) + "/sounds/376737_Skullbeatz___Bad_Cat_Maste.mp3");
    audio.setLooping(true);
    audio.play();

    auto audioNode = createSmiley();
    audioNode->addRef(audio);
    scene.add(audioNode);

    camera.addRef(listener);

    OrbitControls controls{camera, canvas};

    bool play = audio.isPlaying();
    float volume = listener.getMasterVolume();
    ui::Document ui(canvas);
    auto& panel = ui.add<ui::Panel>("Audio settings");
    panel.slider("Volume", volume, 0.f, 1.f).onChange([&](float v) {
        listener.setMasterVolume(v);
    });
    auto& position = panel.vector("Position", audioNode->position);
    for (int axis = 0; axis < 3; ++axis) {
        position.field(axis).setRange(-5, 5);
    }
    panel.checkbox("Play", play).onChange([&](bool) {
        audio.togglePlay();
    });
    panel.body().add<ui::RendererSettings>(*renderer, scene);

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer->setSize(size);
    });

    canvas.animate([&] {
        renderer->render(scene, camera);

        ui.render(*renderer);
    });
}
