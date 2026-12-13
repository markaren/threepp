
#include "threepp/loaders/TextureLoader.hpp"

#include "threepp/loaders/DDSLoader.hpp"
#include "threepp/loaders/EXRLoader.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"

#include <algorithm>
#include <cctype>
#include "threepp/utils/Log.hpp"
#include "threepp/utils/PathText.hpp"
#include <mutex>
#include <regex>
#include <vector>

namespace {
    constinit threepp::log::Category kLog{"loader.image"};
}

using namespace threepp;

namespace {

    bool checkIsJPEG(const std::string& path) {

        static std::regex reg(".*jpe?g", std::regex::icase);

        return std::regex_match(path, reg);
    }

    // Cache key. The same source image can legitimately be loaded in different
    // roles — sRGB base colour vs. linear data map (normal/ORM), flipped vs. not
    // — and those are DIFFERENT textures. Keying on the name alone let the first
    // load win and handed later callers the wrong colour-space/flip.
    std::string cacheKey(const std::string& name, ColorSpace colorSpace, bool flipY) {
        return name + '|' + std::to_string(static_cast<int>(colorSpace)) + (flipY ? "|1" : "|0");
    }

}// namespace

struct TextureLoader::Impl {

    bool useCache_;
    ImageLoader imageLoader_;
    std::unordered_map<std::string, std::weak_ptr<Texture>> cache_;
    // Guards cache_. A TextureLoader is shared across concurrent loads (the app
    // may drive several loadAsync threads), so every cache access must be
    // serialised. The slow decode runs OUTSIDE this lock.
    std::mutex mutex_;

    explicit Impl(bool useCache): useCache_(useCache) {}

    std::shared_ptr<Texture> checkCache(const std::string& name) {

        std::shared_ptr<Texture> tex;

        if (useCache_ && cache_.contains(name)) {
            auto cached = cache_.at(name);
            if (!cached.expired()) {
                tex = cached.lock();
            } else {
                cache_.erase(name);
            }
        }

        return tex;
    }

    std::shared_ptr<Texture> load(const std::filesystem::path& path, ColorSpace colorSpace, bool flipY) {

        const std::string key = cacheKey(utils::pathToUtf8(path), colorSpace, flipY);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto cachedTexture = checkCache(key)) {
                return cachedTexture;
            }
        }

        if (!std::filesystem::exists(path)) {
            THREEPP_LOG(kLog, Error) << "Cannot load " << utils::pathToUtf8(absolute(path)) << ": the file does not exist";
            return nullptr;
        }

        // Decode runs WITHOUT the lock held — it is the slow part, and keeping it
        // unlocked is what lets parallel warm-up threads actually overlap.
        std::shared_ptr<Texture> texture;
        auto ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
        if (ext == ".dds") {
            DDSLoader ddsLoader;
            texture = ddsLoader.load(path);
            if (texture) texture->colorSpace = colorSpace;
        } else if (ext == ".exr" || ext == ".hdr") {
            // HDR formats decode to linear float RGBA, not 8-bit. Without this
            // branch a .hdr fell through to stb's LDR path, which tonemaps it to
            // bytes and returns silently — a dim, clipped environment map that
            // looks like a shading bug rather than a loading one.
            //
            // `colorSpace` is deliberately not applied: the pixels are already
            // scene-linear, and tagging them sRGB would decode them twice.
            if (ext == ".exr") {
                EXRLoader exrLoader;
                texture = exrLoader.load(path, flipY);
            } else {
                RGBELoader rgbeLoader;
                texture = rgbeLoader.load(path, flipY);
            }
        } else {
            const bool isJPEG = checkIsJPEG(utils::pathToUtf8(path));
            auto image = imageLoader_.load(path, isJPEG ? 3 : 4, flipY);
            if (image) {
                texture = Texture::create(*image);
                texture->name = utils::pathToUtf8(path.stem());
                texture->format = isJPEG ? Format::RGB : Format::RGBA;
                // A three-byte-per-pixel image whose rows are not a multiple of
                // four bytes long is misread by GL's default unpack alignment of
                // 4: every row starts a byte or two early, the colour channels
                // rotate down the image, and any local average comes out neutral.
                // The large-scale pattern survives, so it does not look broken --
                // it looks like a GREYSCALE version of the texture. Measured on a
                // 1662-wide pool mosaic: rendered B/R 1.00 against the source's
                // 1.56, while the same image at 1664 wide, or as a 4-channel PNG,
                // was correct. DataTexture and FramebufferTexture already set 1.
                if (texture->format == Format::RGB && (image->width() * 3u) % 4u != 0u) {
                    texture->unpackAlignment = 1;
                }
                texture->colorSpace = colorSpace;
                texture->flipY = flipY;
                texture->needsUpdate();
            }
        }
        if (!texture) return nullptr;

        // Remembered so an exporter can reference the file instead of embedding
        // a base64 copy of it. Set for both decode paths, and before the cache
        // insert so every later sharer of this instance sees it too.
        texture->sourceFile = path;

        std::lock_guard<std::mutex> lock(mutex_);
        // Re-check under the lock: another thread may have decoded the same key
        // while we were decoding — prefer its cached instance so a shared path
        // yields ONE Texture (one GPU upload) instead of one per racing thread.
        if (auto cachedTexture = checkCache(key)) {
            return cachedTexture;
        }
        if (useCache_) cache_[key] = texture;
        return texture;
    }

    std::shared_ptr<Texture> loadFromMemory(const std::string& name, const std::vector<unsigned char>& data,
                                            ColorSpace colorSpace, bool flipY) {

        const std::string key = cacheKey(name, colorSpace, flipY);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (auto cachedTexture = checkCache(key)) {
                return cachedTexture;
            }
        }

        const bool isJPEG = checkIsJPEG(name);
        auto image = imageLoader_.load(data, isJPEG ? 3 : 4, flipY);
        if (!image) return nullptr;

        auto texture = Texture::create(*image);
        texture->name = name;
        texture->format = isJPEG ? Format::RGB : Format::RGBA;
        // Same unpack-alignment trap as the path overload above: three bytes per
        // pixel and a width that is not a multiple of four loads as greyscale.
        if (texture->format == Format::RGB && (image->width() * 3u) % 4u != 0u) {
            texture->unpackAlignment = 1;
        }
        texture->colorSpace = colorSpace;
        texture->flipY = flipY;
        texture->needsUpdate();

        // These pixels have no file of their own — that is what "from memory"
        // means — so the bytes they were decoded from are kept instead, with the
        // row order they were decoded under. An exporter then has something
        // original to store; see Texture::encodedSource.
        texture->encodedSource = Texture::EncodedImage::from(data, flipY);

        std::lock_guard<std::mutex> lock(mutex_);
        if (auto cachedTexture = checkCache(key)) {
            return cachedTexture;
        }
        if (useCache_) cache_[key] = texture;
        return texture;
    }
};

TextureLoader::TextureLoader(bool useCache)
    : pimpl_(std::make_unique<Impl>(useCache)) {}

std::shared_ptr<Texture> TextureLoader::load(const std::filesystem::path& path, ColorSpace colorSpace, bool flipY) {

    return pimpl_->load(path, colorSpace, flipY);
}

std::shared_ptr<Texture> TextureLoader::load(const std::filesystem::path& path, bool flipY) {

    return pimpl_->load(path, ColorSpace::NoColorSpace, flipY);
}

std::shared_ptr<Texture> TextureLoader::loadFromMemory(const std::string& name, const std::vector<unsigned char>& data, bool flipY) {

    return pimpl_->loadFromMemory(name, data, ColorSpace::NoColorSpace, flipY);
}

std::shared_ptr<Texture> TextureLoader::loadFromMemory(const std::string& name, const std::vector<unsigned char>& data,
                                                       ColorSpace colorSpace, bool flipY) {

    return pimpl_->loadFromMemory(name, data, colorSpace, flipY);
}

void TextureLoader::clearCache() {

    std::lock_guard<std::mutex> lock(pimpl_->mutex_);
    pimpl_->cache_.clear();
}

TextureLoader::~TextureLoader() = default;
