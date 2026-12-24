
#include "threepp/textures/Texture.hpp"

#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

using namespace threepp;

namespace {

    std::atomic<uint64_t> textureEdits{0};

}// namespace

Mapping Texture::DEFAULT_MAPPING = Mapping::UV;

Texture::EncodedImage Texture::EncodedImage::from(std::vector<unsigned char> bytes, bool flipY) {

    const auto is = [&](std::initializer_list<unsigned char> magic) {
        return bytes.size() >= magic.size() &&
               std::equal(magic.begin(), magic.end(), bytes.begin());
    };

    std::string extension;
    if (is({0x89, 'P', 'N', 'G'})) extension = ".png";
    else if (is({0xFF, 0xD8, 0xFF})) extension = ".jpg";
    else return {};

    return {std::make_shared<const std::vector<unsigned char>>(std::move(bytes)), std::move(extension), flipY};
}

Texture::Texture(std::vector<Image> image)
    : uuid_(math::generateUUID()),
      images_(std::move(image)) {}

std::shared_ptr<Texture> Texture::create() {
    return std::shared_ptr<Texture>(new Texture({}));
}

std::shared_ptr<Texture> Texture::create(const Image& image) {

    return std::shared_ptr<Texture>(new Texture({image}));
}

std::shared_ptr<Texture> Texture::create(std::vector<Image> image) {

    return std::shared_ptr<Texture>(new Texture(std::move(image)));
}

const std::string& Texture::uuid() const {

    return uuid_;
}

void Texture::setUuid(const std::string& uuid) {

    uuid_ = uuid;
}

Image& Texture::image() {

    if (images_.empty()) {

        throw std::runtime_error("Error, no Image set for texture");
    }

    return images_.front();
}

const Image& Texture::image() const {

    // Same contract as the mutable overload: an image-less texture is a valid
    // construction state, and front() on the empty vector is UB, not an error.
    if (images_.empty()) {

        throw std::runtime_error("Error, no Image set for texture");
    }

    return images_.front();
}

std::vector<Image>& Texture::images() {

    return images_;
}

const std::vector<Image>& Texture::images() const {

    return images_;
}

std::vector<Image>& Texture::mipmaps() {

    return mipmaps_;
}

const std::vector<Image>& Texture::mipmaps() const {

    return mipmaps_;
}

void Texture::updateMatrix() {

    this->matrix.setUvTransform(this->offset.x, this->offset.y, this->repeat.x, this->repeat.y, this->rotation, this->center.x, this->center.y);
}

void Texture::dispose() {

    // Every call, as in three.js. This used to fire once and latch, and the latch
    // outlived whatever the first dispose was for. Tearing a renderer down
    // disposes every texture it knows (GLProperties::dispose), so a texture that
    // went on to a SECOND renderer could never tell that one it was gone: the
    // second renderer's listener stayed registered past the renderer's death. The
    // same went for a texture disposed by hand and then used again, which died
    // without a word and left the caches keyed on a raw Texture* holding its
    // address. Every subscriber removes itself when called, so a repeat dispatch
    // reaches nobody.
    this->dispatchEvent("dispose", this);
}

void Texture::needsUpdate() {

    this->version_++;
    textureEdits.fetch_add(1u, std::memory_order_relaxed);
}

uint64_t Texture::edits() {

    return textureEdits.load(std::memory_order_relaxed);
}

unsigned int Texture::version() const {

    return version_;
}

Texture& Texture::copy(const Texture& source) {

    this->images_ = source.images_;
    this->mipmaps_ = source.mipmaps_;
    this->flipY = source.flipY;

    this->mapping = source.mapping;

    this->wrapS = source.wrapS;
    this->wrapT = source.wrapT;

    this->magFilter = source.magFilter;
    this->minFilter = source.minFilter;

    this->anisotropy = source.anisotropy;

    this->format = source.format;
    this->internalFormat = source.internalFormat;
    this->type = source.type;

    this->offset.copy(source.offset);
    this->repeat.copy(source.repeat);
    this->center.copy(source.center);
    this->rotation = source.rotation;
    this->channel = source.channel;

    this->matrixAutoUpdate = source.matrixAutoUpdate;
    this->matrix.copy(source.matrix);

    this->generateMipmaps = source.generateMipmaps;
    this->unpackAlignment = source.unpackAlignment;
    this->colorSpace = source.colorSpace;

    return *this;
}

std::shared_ptr<Texture> Texture::clone() const {
    auto tex = create();
    tex->copy(*this);

    return tex;
}

Texture::~Texture() {
    dispose();
}
