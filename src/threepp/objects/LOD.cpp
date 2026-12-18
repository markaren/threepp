
#include <algorithm>
#include <memory>

#include "threepp/objects/LOD.hpp"

#include "threepp/cameras/Camera.hpp"

using namespace threepp;

namespace {

    // A level whose object has left the LOD some other way than remove() (its
    // removeFromParent(), clear(), or an add() to another parent) may point at
    // a freed object, so it is found by address alone and never dereferenced.
    bool isChild(const Object3D& lod, const Object3D* object) {
        return std::ranges::find(lod.children, object) != lod.children.end();
    }

}// namespace

const std::string& LOD::type() const {

    static const std::string typeName = "LOD";
    return typeName;
}

std::shared_ptr<LOD> LOD::create() {

    return std::make_shared<LOD>();
}

LOD& LOD::addLevel(Object3D& object, float distance, float hysteresis) {

    distance = std::abs(distance);

    unsigned l;

    for (l = 0; l < levels.size(); l++) {

        if (distance < levels[l].distance) {

            break;
        }
    }

    levels.insert(levels.begin() + l, {distance, &object, hysteresis});

    this->addRef(object);

    return *this;
}

LOD& LOD::addLevel(const std::shared_ptr<Object3D>& object, float distance, float hysteresis) {

    distance = std::abs(distance);

    unsigned l;

    for (l = 0; l < levels.size(); l++) {

        if (distance < levels[l].distance) {

            break;
        }
    }

    levels.insert(levels.begin() + l, {distance, object.get(), hysteresis});

    this->add(object);

    return *this;
}

bool LOD::removeLevel(float distance) {

    distance = std::abs(distance);

    const auto it = std::ranges::find_if(levels, [distance](const Level& level) { return level.distance == distance; });
    if (it == levels.end()) return false;

    Object3D* object = it->object;
    levels.erase(it);
    if (isChild(*this, object)) Object3D::remove(*object);

    return true;
}

void LOD::remove(Object3D& object) {

    std::erase_if(levels, [&object](const Level& level) { return level.object == &object; });

    Object3D::remove(object);
}

size_t LOD::getCurrentLevel() const {

    return _currentLevel;
}

const std::vector<Level>& LOD::getLevels() const {

    return levels;
}

void LOD::update(Camera& camera) {

    static thread_local Vector3 _v1;
    static thread_local Vector3 _v2;

    std::erase_if(levels, [this](const Level& level) { return !isChild(*this, level.object); });

    if (levels.size() > 1) {

        _v1.setFromMatrixPosition(*camera.matrixWorld);
        _v2.setFromMatrixPosition(*this->matrixWorld);

        float distance = _v1.distanceTo(_v2) / camera.zoom;

        levels[0].object->visible = true;

        size_t i, l;

        for (i = 1, l = levels.size(); i < l; i++) {

            // Still visible from the last update: hold it a little nearer than it came in.
            float levelDistance = levels[i].distance;
            if (levels[i].object->visible) {
                levelDistance -= levelDistance * levels[i].hysteresis;
            }

            if (distance >= levelDistance) {

                levels[i - 1].object->visible = false;
                levels[i].object->visible = true;

            } else {

                break;
            }
        }

        this->_currentLevel = i - 1;

        for (; i < l; i++) {

            levels[i].object->visible = false;
        }
    }
}

void LOD::copy(const Object3D& source, bool /*recursive*/) {
    Object3D::copy(source, false);

    if (const auto l = source.as<LOD>()) {

        for (auto level : l->levels) {

            if (!isChild(*l, level.object)) continue;

            this->addLevel(level.object->clone(), level.distance, level.hysteresis);
        }

        this->autoUpdate = l->autoUpdate;
    }
}

std::shared_ptr<Object3D> LOD::createDefault() {

    return create();
}
