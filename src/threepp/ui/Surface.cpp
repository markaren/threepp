
#include "threepp/ui/Surface.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/Raycaster.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace threepp;
using namespace threepp::ui;

Surface::Surface(float width, float height, float density)
    : document_(width, height), density_(density),
      width_(std::max(1, static_cast<int>(std::lround(width * density)))),
      height_(std::max(1, static_cast<int>(std::lround(height * density)))) {

    document_.setSize(static_cast<float>(width_), static_cast<float>(height_), density);

    texture_ = Texture::create(Image(std::vector<unsigned char>(static_cast<size_t>(width_) * height_ * 4, 0), width_, height_));
    texture_->colorSpace = ColorSpace::sRGB;
    texture_->needsUpdate();

    auto material = MeshBasicMaterial::create();
    material->map = texture_;
    material->transparent = true;
    material->toneMapped = false;
    material->side = Side::Double;
    mesh_ = Mesh::create(PlaneGeometry::create(1.f, height / width), material);
    mesh_->name = "ui surface";
}

Surface::~Surface() {
    if (window_) window_->removeInputLayer(*this);
}

void Surface::setBackground(const Rgba& color) {
    background_ = color;
    drawn_ = ~0ull;
}

bool Surface::update(float dt) {

    const DrawList& list = document_.update(dt);
    if (list.version == drawn_) return false;
    drawn_ = list.version;

    const std::uint32_t clear = background_.packed();
    pixels_.resize(static_cast<size_t>(width_) * height_ * 4);
    for (size_t i = 0; i < pixels_.size(); i += 4) std::memcpy(&pixels_[i], &clear, 4);
    list.rasterize(pixels_, width_, height_);

    // A texture's first row is the bottom of the picture.
    auto& out = texture_->image().data<unsigned char>();
    const size_t row = static_cast<size_t>(width_) * 4;
    for (int y = 0; y < height_; ++y) std::memcpy(out.data() + row * (height_ - 1 - y), pixels_.data() + row * y, row);
    texture_->needsUpdate();
    return true;
}

Vector2 Surface::fromUv(const Vector2& uv) const {
    const Size size = document_.size();
    return {uv.x * size.w, (1.f - uv.y) * size.h};
}

void Surface::usePointer(PeripheralsEventSource& window, Camera& camera, std::vector<Object3D*> occluders) {

    if (window_) window_->removeInputLayer(*this);
    window_ = &window;
    camera_ = &camera;
    occluders_ = std::move(occluders);
    // Behind the interfaces already drawn over the scene, which are nearer.
    window_->addInputLayer(*this, /*behind=*/true);
}

std::optional<Vector2> Surface::meets(const Vector2& position) const {

    for (const Object3D* up = mesh_.get(); up; up = up->parent) {
        if (!up->visible) return std::nullopt;
    }
    const auto size = window_->size();
    if (size.width() <= 0 || size.height() <= 0) return std::nullopt;
    const Vector2 ndc(position.x / static_cast<float>(size.width()) * 2.f - 1.f, 1.f - position.y / static_cast<float>(size.height()) * 2.f);

    Raycaster raycaster;
    raycaster.setFromCamera(ndc, *camera_);
    const auto hits = raycaster.intersectObject(*mesh_, false);
    if (hits.empty() || !hits.front().uv) return std::nullopt;
    if (!pressed_) {
        for (Object3D* o : occluders_) {
            const auto nearer = raycaster.intersectObject(*o, true);
            for (const auto& n : nearer) {
                if (n.object != mesh_.get() && n.distance < hits.front().distance - 1.0e-4f) return std::nullopt;
            }
        }
    }
    return fromUv(*hits.front().uv);
}

bool Surface::onMouseMove(const Vector2& pos) {
    const auto at = meets(pos);
    if (!at) {
        // A drag that runs off the edge of the panel goes on when it is back.
        if (!pressed_) document_.pointerLeave();
        return pressed_ != 0;
    }
    return document_.pointerMove(*at, Document::heldMods(*window_)) || pressed_;
}

bool Surface::onMouseDown(int button, const Vector2& pos) {
    const auto at = meets(pos);
    if (!at) {
        document_.closePopup();
        document_.focus(nullptr);
        return false;
    }
    const int mods = Document::heldMods(*window_);
    document_.pointerMove(*at, mods);
    if (!document_.pointerDown(button, mods)) {
        document_.pointerUp(button, mods);
        return false;
    }
    pressed_ |= 1 << button;
    return true;
}

bool Surface::onMouseUp(int button, const Vector2& pos) {
    const int bit = 1 << button;
    if (!(pressed_ & bit)) return false;
    const int mods = Document::heldMods(*window_);
    if (const auto at = meets(pos)) document_.pointerMove(*at, mods);
    else document_.pointerLeave();
    pressed_ &= ~bit;
    document_.pointerUp(button, mods);
    return true;
}

bool Surface::onMouseWheel(const Vector2& delta) {
    return meets(window_->mousePosition()) && document_.wheel(delta, Document::heldMods(*window_));
}

void Surface::onMouseLost() { document_.pointerLeave(); }

bool Surface::onKey(const KeyEvent& event, bool down) { return document_.key(event.key, down, event.mods); }

bool Surface::onText(char32_t character) { return document_.text(character); }
