// Object3D::clone() builds the copy through createDefault(), which returns a
// plain Object3D unless the class overrides it. Classes that did not came back
// as their nearest overriding base (a LineSegments as a Line, drawn as a
// strip) or as a bare Object3D (lights, cameras, scenes), and the editor's
// Duplicate command goes through clone().

#include <catch2/catch_test_macros.hpp>

#include "threepp/animation/AnimationClip.hpp"
#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/RectAreaLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/lights/SpotLightShadow.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sky.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"

#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/helpers/ArrowHelper.hpp"
#include "threepp/helpers/AxesHelper.hpp"
#include "threepp/helpers/GridHelper.hpp"
#include "threepp/helpers/PlaneHelper.hpp"
#include "threepp/helpers/PolarGridHelper.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/ParticleSprites.hpp"
#include "threepp/objects/Reflector.hpp"
#include "threepp/objects/Robot.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/objects/Text.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/objects/Water.hpp"
#include "threepp/objects/Windscreen.hpp"
#include "threepp/splats/SplatData.hpp"

#include <cmath>
#include <typeinfo>
#include <vector>

using namespace threepp;

namespace {

    SplatData someSplats() {

        SplatGenerator::Options options;
        options.count = 20;
        options.shDegree = 0;
        options.includeDegenerates = false;
        return SplatGenerator::generate(options);
    }

}// namespace

TEST_CASE("clone keeps the concrete type") {

    const auto geometry = BoxGeometry::create();

    const std::vector<std::shared_ptr<Object3D>> objects{
            Group::create(),
            Mesh::create(geometry, MeshBasicMaterial::create()),
            Line::create(geometry, LineBasicMaterial::create()),
            LineSegments::create(geometry, LineBasicMaterial::create()),
            LineLoop::create(geometry, LineBasicMaterial::create()),
            Points::create(geometry),
            Sprite::create(),
            InstancedMesh::create(geometry, MeshBasicMaterial::create(), 3),
            SkinnedMesh::create(geometry, MeshBasicMaterial::create()),
            PerspectiveCamera::create(),
            OrthographicCamera::create(),
            AmbientLight::create(),
            HemisphereLight::create(),
            DirectionalLight::create(),
            PointLight::create(),
            SpotLight::create(),
            RectAreaLight::create(),
            Scene::create(),
            Sky::create(),
            GrassMesh::create(geometry, MeshBasicMaterial::create()),
            Windscreen::create(),
    };

    for (const auto& object : objects) {

        INFO(object->type());

        const auto clone = object->clone();
        REQUIRE(clone != nullptr);
        CHECK(typeid(*clone) == typeid(*object));
        CHECK(clone->type() == object->type());
    }
}

TEST_CASE("cameras clone their projection") {

    auto perspective = PerspectiveCamera::create(35, 1.5f, 0.3f, 400);
    perspective->zoom = 2;
    perspective->focus = 4;
    perspective->filmGauge = 24;
    perspective->setViewOffset(200, 100, 10, 20, 50, 40);

    const auto p = perspective->clone<PerspectiveCamera>();
    REQUIRE(p != nullptr);
    CHECK(p->fov == 35);
    CHECK(p->aspect == 2);// setViewOffset sets it to fullWidth / fullHeight
    CHECK(p->nearPlane == 0.3f);
    CHECK(p->farPlane == 400);
    CHECK(p->zoom == 2);
    CHECK(p->focus == 4);
    CHECK(p->filmGauge == 24);
    REQUIRE(p->view.has_value());
    CHECK(p->view->offsetX == 10);
    CHECK(p->projectionMatrix == perspective->projectionMatrix);

    auto ortho = OrthographicCamera::create(-3, 3, 2, -2, 1, 50);
    const auto o = ortho->clone<OrthographicCamera>();
    REQUIRE(o != nullptr);
    CHECK(o->left == -3);
    CHECK(o->right == 3);
    CHECK(o->top == 2);
    CHECK(o->bottom == -2);
    CHECK(o->farPlane == 50);
    CHECK(o->projectionMatrix == ortho->projectionMatrix);
}

TEST_CASE("lights clone their shadow settings and target") {

    Object3D aim;

    auto directional = DirectionalLight::create(0xff0000, 3);
    directional->castShadow = true;
    directional->shadow->bias = -0.001f;
    directional->shadow->normalBias = 0.02f;
    directional->shadow->radius = 4;
    directional->shadow->mapSize.set(512, 256);
    auto* shadowCamera = directional->shadow->camera->as<OrthographicCamera>();
    shadowCamera->left = -40;
    shadowCamera->right = 40;
    shadowCamera->farPlane = 90;
    directional->setTarget(aim);

    const auto d = directional->clone<DirectionalLight>();
    REQUIRE(d != nullptr);
    CHECK(d->intensity == 3);
    CHECK(d->castShadow);
    CHECK(d->shadow != directional->shadow);
    CHECK(d->shadow->bias == -0.001f);
    CHECK(d->shadow->normalBias == 0.02f);
    CHECK(d->shadow->radius == 4);
    CHECK(d->shadow->mapSize == Vector2(512, 256));
    const auto* dCamera = d->shadow->camera->as<OrthographicCamera>();
    REQUIRE(dCamera != nullptr);
    CHECK(dCamera->left == -40);
    CHECK(dCamera->right == 40);
    CHECK(dCamera->farPlane == 90);
    CHECK(&d->target() == &aim);

    auto spot = SpotLight::create(0xffffff, 1, 12, 0.4f, 0.2f, 2);
    dynamic_cast<SpotLightShadow&>(*spot->shadow).focus = 0.5f;
    spot->setTarget(aim);

    const auto s = spot->clone<SpotLight>();
    REQUIRE(s != nullptr);
    CHECK(s->distance == 12);
    CHECK(s->angle == 0.4f);
    CHECK(dynamic_cast<SpotLightShadow&>(*s->shadow).focus == 0.5f);
    CHECK(&s->target() == &aim);

    auto point = PointLight::create(0x00ff00, 5, 20, 2);
    point->shadow->mapSize.set(128, 128);

    const auto pl = point->clone<PointLight>();
    REQUIRE(pl != nullptr);
    CHECK(pl->color == Color(0x00ff00));
    CHECK(pl->intensity == 5);
    CHECK(pl->distance == 20);
    CHECK(pl->decay == 2);
    CHECK(pl->shadow->mapSize == Vector2(128, 128));
}

TEST_CASE("a light aiming at its own child aims its clone at the clone's child") {

    // GLTFLoader aims a directional or spot light at a "target" child one unit down
    // its -Z. A clone that kept the source's pointer aimed at the source's child,
    // which dies with the source: the renderers then read freed memory.
    const auto worldPosition = [](const Object3D& o) {
        Vector3 at;
        at.setFromMatrixPosition(*o.matrixWorld);
        return at;
    };

    SECTION("a directional light's target child, cloned through its parent") {
        auto root = Group::create();
        auto light = DirectionalLight::create();
        light->position.set(0, 0, 0);
        auto spacer = Object3D::create();// the target is not the first child
        light->add(spacer);
        auto target = Object3D::create();
        target->position.set(0, 0, -1);
        light->add(target);
        light->setTarget(*target);
        auto holder = Group::create();
        holder->position.set(5, 0, 0);
        holder->add(light);
        root->add(holder);

        auto copy = root->clone<Group>();
        root.reset();
        holder.reset();
        light.reset();
        target.reset();

        copy->position.set(0, 10, 0);
        copy->updateMatrixWorld(true);
        auto* copiedLight = copy->children[0]->children[0]->as<DirectionalLight>();
        REQUIRE(copiedLight != nullptr);
        REQUIRE(copiedLight->children.size() == 2);
        CHECK(&copiedLight->target() == copiedLight->children[1]);
        CHECK(worldPosition(copiedLight->target()) == Vector3(5, 10, -1));
    }

    SECTION("a spot light's target grandchild, cloned directly") {
        auto light = SpotLight::create();
        auto arm = Object3D::create();
        arm->position.set(0, 0, -2);
        light->add(arm);
        auto target = Object3D::create();
        target->position.set(1, 0, 0);
        arm->add(target);
        light->setTarget(*target);

        auto copy = light->clone<SpotLight>();
        light.reset();
        arm.reset();
        target.reset();

        REQUIRE(copy->children.size() == 1);
        REQUIRE(copy->children[0]->children.size() == 1);
        CHECK(&copy->target() == copy->children[0]->children[0]);
    }

    SECTION("a copy without the children falls back to the default target") {
        auto light = SpotLight::create();
        auto target = Object3D::create();
        light->add(target);
        light->setTarget(*target);

        auto copy = SpotLight::create();
        copy->copy(*light, false);
        CHECK(&copy->target() != target.get());
        light.reset();
        target.reset();

        CHECK(copy->children.empty());
        CHECK(copy->target().parent == nullptr);
        CHECK(worldPosition(copy->target()) == Vector3(0, 0, 0));
    }
}

TEST_CASE("a RectAreaLight clone keeps its size and has one quad") {

    auto light = RectAreaLight::create(0xffffff, 2, 3, 0.5f);
    auto marker = Group::create();
    marker->name = "marker";
    light->add(marker);

    const auto clone = light->clone<RectAreaLight>();
    REQUIRE(clone != nullptr);
    CHECK(clone->width == 3);
    CHECK(clone->height == 0.5f);
    CHECK(clone->intensity == 2);

    // Its own quad plus the cloned marker, not a second quad.
    REQUIRE(clone->children.size() == light->children.size());
    CHECK(clone->getObjectByName("marker") != nullptr);
    CHECK(clone->getObjectByName("marker") != marker.get());
    CHECK(clone->mesh()->visible);

    // A quad that was hidden is hidden in the clone too, and each light colours its own.
    light->mesh()->visible = false;
    const auto dark = light->clone<RectAreaLight>();
    CHECK_FALSE(dark->mesh()->visible);
    dark->intensity = 5;
    dark->updateMatrixWorld();
    light->updateMatrixWorld();
    CHECK(dark->mesh()->materialAs<MeshStandardMaterial>()->emissiveIntensity == 5);
    CHECK(light->mesh()->materialAs<MeshStandardMaterial>()->emissiveIntensity == 2);
    CHECK(light->clone<RectAreaLight>(false)->children.size() == 1);
}

TEST_CASE("an InstancedMesh clone copies its instances") {

    auto mesh = InstancedMesh::create(BoxGeometry::create(), MeshBasicMaterial::create(), 4);
    Matrix4 m;
    m.makeTranslation(1, 2, 3);
    mesh->setMatrixAt(2, m);
    mesh->setColorAt(1, Color(0xff8000));
    mesh->setCount(3);

    const auto clone = mesh->clone<InstancedMesh>();
    REQUIRE(clone != nullptr);
    CHECK(clone->geometry() == mesh->geometry());
    CHECK(clone->count() == 3);

    Matrix4 read;
    clone->getMatrixAt(2, read);
    CHECK(read == m);

    Color color;
    clone->getColorAt(1, color);
    CHECK(color == Color(0xff8000));

    // The instance buffers are the clone's own.
    CHECK(clone->instanceMatrix() != mesh->instanceMatrix());
    CHECK(clone->instanceColor() != mesh->instanceColor());
    mesh->setMatrixAt(2, Matrix4());
    clone->getMatrixAt(2, read);
    CHECK(read == m);
}

TEST_CASE("a SkinnedMesh clone shares the skeleton and keeps the bind matrices") {

    auto bone = Bone::create();
    auto skeleton = Skeleton::create({bone});

    auto mesh = SkinnedMesh::create(BoxGeometry::create(), MeshBasicMaterial::create());
    Matrix4 bindMatrix;
    bindMatrix.makeTranslation(0, 1, 0);
    mesh->bind(skeleton, bindMatrix);
    mesh->bindMode = SkinnedMesh::BindMode::Detached;

    const auto clone = mesh->clone<SkinnedMesh>();
    REQUIRE(clone != nullptr);
    CHECK(clone->skeleton == skeleton);
    CHECK(clone->bindMode == SkinnedMesh::BindMode::Detached);
    CHECK(clone->bindMatrix == mesh->bindMatrix);
    CHECK(clone->bindMatrixInverse == mesh->bindMatrixInverse);
}

TEST_CASE("a Scene clone keeps background and fog") {

    auto scene = Scene::create();
    scene->background = Color(0x102030);
    scene->fog = Fog(0x405060, 2, 80);
    scene->heightFog = HeightFog{0.01f, 2.f, 30.f};
    scene->autoUpdate = false;
    scene->add(Mesh::create(BoxGeometry::create(), MeshBasicMaterial::create()));

    const auto clone = scene->clone<Scene>();
    REQUIRE(clone != nullptr);
    REQUIRE(clone->background.isColor());
    CHECK(clone->background.color() == Color(0x102030));
    REQUIRE(clone->fog.has_value());
    CHECK(std::get<Fog>(*clone->fog) == Fog(0x405060, 2, 80));
    CHECK(clone->heightFog == scene->heightFog);
    CHECK_FALSE(clone->autoUpdate);
    CHECK(clone->children.size() == 1);
}

TEST_CASE("a GrassMesh clone keeps its wind and shares geometry and material") {

    auto grass = GrassMesh::create(BoxGeometry::create(), MeshBasicMaterial::create());
    grass->params.windStrength = 0.5f;
    grass->params.windDir.set(0.f, 1.f);
    grass->params.maxAnimDistance = 40.f;
    grass->params.bladeHeight = 0.3f;

    const auto clone = grass->clone<GrassMesh>();
    REQUIRE(clone);
    CHECK(clone->params.windStrength == 0.5f);
    CHECK(clone->params.windDir.y == 1.f);
    CHECK(clone->params.maxAnimDistance == 40.f);
    CHECK(clone->params.bladeHeight == 0.3f);
    CHECK(clone->geometry() == grass->geometry());
    CHECK(clone->material() == grass->material());
}

TEST_CASE("a Sky clone shares the source's geometry and material") {

    auto sky = Sky::create();
    sky->scale.setScalar(450000.f);

    const auto clone = sky->clone<Sky>();
    REQUIRE(clone);
    CHECK(clone->scale.x == 450000.f);
    CHECK(clone->geometry() == sky->geometry());
    CHECK(clone->material() == sky->material());
}

TEST_CASE("clone carries the animations") {

    auto group = Group::create();
    group->animations.push_back(std::make_shared<AnimationClip>("walk"));
    group->add(Group::create());
    group->children[0]->animations.push_back(std::make_shared<AnimationClip>("wave"));

    const auto clone = group->clone();
    REQUIRE(clone->animations.size() == 1);
    CHECK(clone->animations[0] == group->animations[0]);
    REQUIRE(clone->children.size() == 1);
    REQUIRE(clone->children[0]->animations.size() == 1);
    CHECK(clone->children[0]->animations[0]->name() == "wave");
}

TEST_CASE("removing a LOD level's object removes its level") {

    auto lod = LOD::create();
    auto near = Group::create();
    auto mid = Group::create();
    auto far = Group::create();
    lod->addLevel(near, 0).addLevel(mid, 10).addLevel(far, 50);

    lod->remove(*mid);
    REQUIRE(lod->getLevels().size() == 2);
    CHECK(lod->getLevels()[0].object == near.get());
    CHECK(lod->getLevels()[1].object == far.get());

    CHECK(lod->removeLevel(50));
    CHECK_FALSE(lod->removeLevel(50));
    REQUIRE(lod->getLevels().size() == 1);
    CHECK(lod->children.size() == 1);
    CHECK(far->parent == nullptr);

    const auto clone = lod->clone<LOD>();
    REQUIRE(clone);
    CHECK(clone->getLevels().size() == 1);
}

TEST_CASE("a LOD level whose object left it another way is dropped, not used") {

    auto lod = LOD::create();
    lod->addLevel(Group::create(), 0);
    lod->addLevel(Group::create(), 10);
    lod->addLevel(Group::create(), 20);

    // The LOD owned that object alone, so this frees it.
    lod->children[1]->removeFromParent();

    auto camera = PerspectiveCamera::create();
    camera->position.z = 15;
    camera->updateMatrixWorld();
    lod->updateMatrixWorld();

    CHECK(lod->clone<LOD>()->getLevels().size() == 2);

    lod->update(*camera);
    REQUIRE(lod->getLevels().size() == 2);
    CHECK(lod->getLevels()[1].distance == 20.f);
}

TEST_CASE("clone keeps the type of objects with parts or resources of their own") {

    const auto plane = PlaneGeometry::create();
    const auto font = FontLoader().defaultFont();

    const std::vector<std::shared_ptr<Object3D>> objects{
            Water::create(plane),
            Reflector::create(plane),
            SplatCloud::create(someSplats()),
            ParticleSprites::create(4),
            Robot::create(),
            TextSprite::create(font),
            Text2D::create(TextGeometry::Options(font), "a"),
            Text3D::create(ExtrudeTextGeometry::Options(font, 1.f), "a"),
            GridHelper::create(),
            AxesHelper::create(1),
            PolarGridHelper::create(),
            ArrowHelper::create(),
            PlaneHelper::create(Plane()),
    };

    for (const auto& object : objects) {

        INFO(typeid(*object).name());

        const auto clone = object->clone();
        REQUIRE(clone != nullptr);
        CHECK(typeid(*clone) == typeid(*object));
        CHECK(clone->children.size() == object->children.size());
    }
}

TEST_CASE("a Water or Reflector clone draws its own mirror") {

    auto water = Water::create(PlaneGeometry::create());
    auto* source = water->materialAs<ShaderMaterial>();
    source->uniforms.at("distortionScale").setValue(3.f);

    const auto waterClone = water->clone<Water>();
    REQUIRE(waterClone);
    auto* copy = waterClone->materialAs<ShaderMaterial>();
    REQUIRE(copy);
    CHECK(copy != source);
    CHECK(waterClone->geometry() == water->geometry());
    CHECK(copy->uniforms.at("distortionScale").value<float>() == 3.f);
    for (const auto name : {"mirrorSampler", "mirrorDepth", "refractionSampler", "refractionDepth", "displacementMap0", "derivativeMap2"}) {
        INFO(name);
        CHECK(copy->uniforms.at(name).value<Texture*>() != source->uniforms.at(name).value<Texture*>());
    }

    auto reflector = Reflector::create(PlaneGeometry::create());
    const auto reflectorClone = reflector->clone<Reflector>();
    REQUIRE(reflectorClone);
    auto* a = reflector->materialAs<ShaderMaterial>();
    auto* b = reflectorClone->materialAs<ShaderMaterial>();
    CHECK(a != b);
    CHECK(a->uniforms.at("tDiffuse").value<Texture*>() != b->uniforms.at("tDiffuse").value<Texture*>());
}

TEST_CASE("a SplatCloud clone shares the splats, and its setters follow a new material") {

    auto cloud = SplatCloud::create(someSplats());
    cloud->setPointMix(0.25f);

    const auto clone = cloud->clone<SplatCloud>();
    REQUIRE(clone);
    CHECK(&clone->data() == &cloud->data());
    CHECK(clone->geometry() != cloud->geometry());
    CHECK(clone->material() != cloud->material());
    CHECK(clone->pointMix() == 0.25f);

    // The editor's Duplicate gives the clone a copy of its material.
    clone->setMaterial(clone->material()->clone());
    clone->setPointMix(0.75f);
    CHECK(clone->materialAs<RawShaderMaterial>()->uniforms.at("splatPointMix").value<float>() == 0.75f);
    CHECK(cloud->materialAs<RawShaderMaterial>()->uniforms.at("splatPointMix").value<float>() == 0.25f);
}

TEST_CASE("particle clones have particles of their own") {

    auto sprites = ParticleSprites::create(2);
    sprites->set(1, {1, 2, 3}, 0.5f, 1.f);
    sprites->setAnisotropy(0.1f);
    sprites->add(Group::create());

    const auto clone = sprites->clone<ParticleSprites>();
    REQUIRE(clone);
    REQUIRE(clone->children.size() == 2);
    CHECK(clone->anisotropy() == 0.1f);
    CHECK(clone->mesh().geometry() != sprites->mesh().geometry());

    const auto positions = [](ParticleSprites& s) {
        return s.mesh().geometry()->getAttribute<float>("position")->array();
    };
    CHECK(positions(*clone) == positions(*sprites));
    clone->set(1, {0, 0, 0}, 1.f, 1.f);
    CHECK(positions(*clone) != positions(*sprites));
}

TEST_CASE("an ArrowHelper clone has its own parts and colour") {

    auto arrow = ArrowHelper::create();
    arrow->setLength(3.f);

    const auto clone = arrow->clone<ArrowHelper>();
    REQUIRE(clone);
    REQUIRE(clone->children.size() == 2);
    CHECK(clone->children[1]->position.y == 3.f);

    const auto colorOf = [](const ArrowHelper& a) { return a.children[0]->materialAs<LineBasicMaterial>()->color; };
    clone->setColor(0xff0000);
    CHECK(colorOf(*clone) == Color(0xff0000));
    CHECK(colorOf(*arrow) == Color(0xffff00));
}

TEST_CASE("a TextSprite clone writes on its own") {

    auto label = TextSprite::create(FontLoader().defaultFont(), 2.f);
    label->setText("one");
    label->screenSpace = true;
    label->screenAnchor.set(1.f, 0.5f);

    const auto clone = label->clone<TextSprite>();
    REQUIRE(clone);
    CHECK(clone->getText() == "one");
    CHECK(clone->screenSpace);
    CHECK(clone->screenAnchor == Vector2(1.f, 0.5f));
    CHECK(clone->scale.x == label->scale.x);
    CHECK(clone->materialAs<SpriteMaterial>()->map != label->materialAs<SpriteMaterial>()->map);

    clone->setText("something longer");
    CHECK(label->getText() == "one");
    CHECK(clone->scale.x > label->scale.x);
}

TEST_CASE("a Robot clone drives its own joints, also with the source gone") {

    auto robot = Robot::create();
    {
        auto base = Group::create();
        base->name = "base";
        auto arm = Group::create();
        arm->name = "arm";
        arm->add(ArrowHelper::create());// a node with parts of its own, ahead of the tip
        auto tip = Object3D::create();
        tip->name = "tip";
        tip->position.set(1, 0, 0);
        arm->add(tip);
        auto joint = Object3D::create();
        joint->name = "shoulder";
        joint->position.set(0, 0.5f, 0);

        robot->addLink(base);
        robot->addLink(arm);
        Robot::JointInfo info;
        info.axis.set(0, 0, 1);
        info.type = Robot::JointType::Revolute;
        info.name = "shoulder";
        info.parent = "base";
        info.child = "arm";
        robot->addJoint(joint, info);
        robot->finalize();
    }
    robot->setJointValue(0, 0.3f);

    const auto tipOf = [](Robot& r) {
        r.updateMatrixWorld(true);
        Vector3 at;
        r.getObjectByName("tip")->getWorldPosition(at);
        return at;
    };
    const auto isAt = [&tipOf](Robot& r, float angle) {
        const auto at = tipOf(r);
        return std::abs(at.x - std::cos(angle)) < 1e-5f && std::abs(at.y - (0.5f + std::sin(angle))) < 1e-5f;
    };

    const auto clone = robot->clone<Robot>();
    REQUIRE(clone);
    REQUIRE(clone->numDOF() == 1);
    CHECK(clone->getJointValue(0) == 0.3f);
    CHECK(clone->links()[1] != robot->links()[1]);
    CHECK(clone->jointNodes()[0] != robot->jointNodes()[0]);
    CHECK(clone->jointNodes()[0].get() == clone->getObjectByName("shoulder"));
    CHECK(clone->endEffectorLink() == robot->endEffectorLink());

    clone->setJointValue(0, 1.f);
    CHECK(isAt(*clone, 1.f));
    CHECK(isAt(*robot, 0.3f));

    robot.reset();
    clone->setJointValue(0, -0.5f);
    CHECK(isAt(*clone, -0.5f));
}
