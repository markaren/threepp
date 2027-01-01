#include "threepp/extras/vegetation/TreeLod.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/objects/InstancedMesh.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

using namespace threepp;
using namespace threepp::vegetation;

Stand::Stand(std::vector<TreeLevel> levels, std::vector<Matrix4> places, float cellSize, const Vector3& middle, std::vector<Color> colors)
    : forms_(std::move(levels)), places_(std::move(places)), colors_(std::move(colors)), cellSize_(cellSize), middle_(middle) {

    std::ranges::stable_sort(forms_, {}, &TreeLevel::distance);
    build();
}

void Stand::plant(std::vector<Matrix4> places, std::vector<Color> colors) {

    places_ = std::move(places);
    colors_ = std::move(colors);
    build();
}

void Stand::build() {

    if (!colors_.empty() && colors_.size() != places_.size()) throw std::invalid_argument("Stand: `colors` must hold one to a place");
    const auto before = std::exchange(field_, nullptr);
    if (before) remove(*before);

    // A level comes at its distance, and stays until the camera is kLodHysteresis nearer. The field counts from the other end.
    std::vector<ScatterField::Level> levels;
    float farthest = 1e9f;
    for (const TreeLevel& form : forms_) {
        const float from = levels.empty() ? 0.f : form.distance * (1.f - kLodHysteresis) * zoom_;
        std::vector<ScatterField::Part> parts;
        if (form.trunk && form.trunkMaterial) parts.push_back({form.trunk, form.trunkMaterial});
        if (form.foliage && form.foliageMaterial) parts.push_back({form.foliage, form.foliageMaterial});
        if (parts.empty()) {// a form of nothing: from there on none is drawn
            farthest = from;
            break;
        }
        levels.push_back({parts.front().geometry, from, 0.f, parts.front().material, {parts.begin() + 1, parts.end()}});
    }
    if (levels.empty() || places_.empty()) return;

    // The middle of what stands in each cell.
    struct Cell {
        Vector3 sum;
        float trees = 0.f;
    };
    std::map<std::pair<int, int>, Cell> cells;
    const auto cellOf = [&](const Matrix4& place) -> Cell& {
        return cells[{static_cast<int>(std::floor(place.elements[12] / cellSize_)), static_cast<int>(std::floor(place.elements[14] / cellSize_))}];
    };
    for (const Matrix4& place : places_) {
        Cell& cell = cellOf(place);
        cell.sum.add(Vector3(middle_).applyMatrix4(place));
        ++cell.trees;
    }
    std::vector<ScatterField::Place> at;
    std::vector<Vector3> points;
    at.reserve(places_.size());
    points.reserve(places_.size());
    for (std::size_t i = 0; i < places_.size(); ++i) {
        const Matrix4& place = places_[i];
        const Cell& cell = cellOf(place);
        at.push_back({place, colors_.empty() ? Color(1.f, 1.f, 1.f) : colors_[i]});
        points.push_back(cell.sum / cell.trees);
    }
    field_ = std::make_shared<ScatterField>(levels, nullptr, std::move(at), farthest, 0.f, std::vector<Vector3>{}, points);
    field_->keepGroups();
    // Each tree is there in its farthest form until a renderer says where it is seen from.
    field_->update(points.front() + Vector3(0.f, 1e7f, 0.f));
    if (before) dressAs(*before);
    add(field_);
}

void Stand::dressAs(const Object3D& field) {

    if (!field_) return;
    for (std::size_t i = 0; i < std::min(field.children.size(), field_->children.size()); ++i) {
        const auto* was = field.children[i]->as<InstancedMesh>();
        auto* is = field_->children[i]->as<InstancedMesh>();
        if (!was) continue;
        is->castShadow = was->castShadow;
        is->receiveShadow = was->receiveShadow;
        is->layers = was->layers;
        is->sway = was->sway;
    }
}

bool Stand::isOwnPart(const Object3D& child) const {

    return &child == field_.get();
}

void Stand::update(Camera& camera) {

    if (!field_) return;
    // As LOD has it: metres in the world, over the camera's zoom. The field is made for more than that, and again where it is
    // more still: while a camera zooms in, that is a few times and not in every frame.
    const float zoom = camera.zoom / matrixWorld->getMaxScaleOnAxis();
    if (zoom > zoom_) {
        zoom_ = 1.5f * zoom;
        build();
        field_->updateMatrixWorld(true);// the scene's matrices are done by now, and it is drawn in this frame
    }
    field_->setReach(zoom / zoom_);
    Vector3 eye;
    eye.setFromMatrixPosition(*camera.matrixWorld).applyMatrix4(Matrix4(*matrixWorld).invert());
    field_->update(eye);
}

void Stand::copy(const Object3D& source, bool recursive) {

    LOD::copy(source, recursive);
    const auto* stand = source.as<Stand>();
    if (!stand) return;
    forms_ = stand->forms_;
    places_ = stand->places_;
    colors_ = stand->colors_;
    cellSize_ = stand->cellSize_;
    middle_ = stand->middle_;
    zoom_ = stand->zoom_;
    build();
    if (stand->field_ && field_) dressAs(*stand->field_);
}

std::shared_ptr<Object3D> Stand::createDefault() {

    return std::make_shared<Stand>();
}
