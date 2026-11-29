
#include "GLCubeMaps.hpp"

#include "GLPMREM.hpp"

#include "threepp/renderers/GLCubeRenderTarget.hpp"
#include "threepp/textures/Texture.hpp"

#include <utility>
#include <vector>

using namespace threepp;
using namespace threepp::gl;

namespace {

    void mapTextureMapping(Texture& texture, Mapping mapping) {

        if (mapping == Mapping::EquirectangularReflection) {

            texture.mapping = Mapping::CubeReflection;

        } else if (mapping == Mapping::EquirectangularRefraction) {

            texture.mapping = Mapping::CubeRefraction;
        }
    }

}// namespace

GLCubeMaps::GLCubeMaps(GLRenderer& renderer)
    : renderer(renderer), onSourceDispose_(this) {}

void GLCubeMaps::watch(Texture* texture) {

    if (watched_.insert(texture).second) {
        texture->addEventListener("dispose", onSourceDispose_);
    }
}

void GLCubeMaps::forget(Texture* texture) {

    cubemaps.erase(texture);
    pmrems.erase(texture);
    cubePmrems.erase(texture);
    watched_.erase(texture);
}

void GLCubeMaps::SourceTextureEventListener::onEvent(Event& event) {

    const auto texture = std::any_cast<Texture*>(event.target);

    texture->removeEventListener("dispose", *this);

    scope_->forget(texture);
}

GLCubeMaps::~GLCubeMaps() {

    // The listener holds a raw `this`, so every subscription has to be dropped
    // before this object goes away. A source texture routinely outlives the
    // renderer (a scene holds it), and its destructor dispatches "dispose".
    unwatchAll();
}

void GLCubeMaps::unwatchAll() {

    // Every pointer in here belongs to a live texture: ~Texture dispatches
    // "dispose", which runs forget() and takes it out of this set.
    for (auto* texture : watched_) {
        texture->removeEventListener("dispose", onSourceDispose_);
    }
    watched_.clear();
}

Texture* GLCubeMaps::get(Texture* texture) {

    if (texture) {

        const auto mapping = texture->mapping;

        if (mapping == Mapping::EquirectangularReflection || mapping == Mapping::EquirectangularRefraction) {

            if (const auto it = cubemaps.find(texture); it != cubemaps.end() && it->second.version == texture->version()) {

                const auto cubemap = it->second.target->texture.get();
                mapTextureMapping(*cubemap, texture->mapping);
                return cubemap;

            } else {

                const auto& image = texture->image();

                if (image.height() > 0) {

                    const auto& currentRenderTarget = renderer.getRenderTarget();

                    const auto version = texture->version();
                    auto renderTarget = std::make_unique<GLCubeRenderTarget>(image.height() / 2);
                    renderTarget->fromEquirectangularTexture(renderer, *texture);
                    // Replaces the entry of an earlier version, and frees what it held.
                    cubemaps[texture] = CubemapEntry{std::move(renderTarget), version};
                    watch(texture);

                    renderer.setRenderTarget(currentRenderTarget);

                    auto* cubemap = cubemaps[texture].target->texture.get();
                    mapTextureMapping(*cubemap, texture->mapping);
                    return cubemap;

                } else {

                    cubemaps.erase(texture);
                    return nullptr;
                }
            }
        }
    }

    return texture;
}

Texture* GLCubeMaps::getPMREM(Texture* texture) {

    if (!texture) return nullptr;

    const auto mapping = texture->mapping;
    const bool isEquirect = mapping == Mapping::EquirectangularReflection ||
                            mapping == Mapping::EquirectangularRefraction;
    if (!isEquirect) return texture;

    if (const auto it = pmrems.find(texture); it != pmrems.end() && it->second.version == texture->version()) {
        return it->second.target->texture.get();
    }

    const auto& image = texture->image();
    if (image.height() == 0) {
        pmrems.erase(texture);
        return nullptr;
    }

    if (!pmremGenerator) {
        pmremGenerator = std::make_unique<GLPMREM>(renderer);
    }

    // ONE-SUN POLICY (shared with the Vulkan deferred path). Detect the HDRI's
    // sun disc and prefilter strips 1+ from a copy with the disc replaced by its
    // surround; GLRenderer re-injects the removed energy as a single analytic
    // directional light. Without this, every diffuse surface is lit by the baked
    // sun PLUS the scene's own DirectionalLight — the brighter, yellow-shifted,
    // flat-shadowed GL look. Float RGBA only: that is what the HDR loaders emit
    // and the only layout the detector reads (and all Vulkan accepts too).
    EnvSunExtract sun;
    std::shared_ptr<Texture> sunClamped;
    // A GPU-rendered source (PMREMGenerator::fromScene, any render target) has
    // no CPU pixels to scan: its Image is an empty byte vector, so it is not
    // float and the detector never runs. The size check keeps a float Image
    // that only carries dimensions from reaching it either.
    const bool hasCpuPixels = image.isFloat() && image.channels() == 4 &&
                              image.data<float>().size() >= static_cast<size_t>(image.width()) * image.height() * 4;
    if (envSunExtraction && hasCpuPixels) {
        std::vector<float> clamped;
        if (extractEnvSun(image.width(), image.height(),
                          image.data<float>().data(), clamped, sun)) {
            std::vector<Image> images;
            images.emplace_back(std::move(clamped), image.width(), image.height(), 0u);
            sunClamped = Texture::create(std::move(images));
            sunClamped->name = texture->name + ".sunClamped";
            sunClamped->format = texture->format;
            sunClamped->type = texture->type;
            sunClamped->colorSpace = texture->colorSpace;
            sunClamped->mapping = texture->mapping;
            sunClamped->wrapS = texture->wrapS;
            sunClamped->wrapT = texture->wrapT;
            sunClamped->minFilter = texture->minFilter;
            sunClamped->magFilter = texture->magFilter;
            // The prefilter shader reads the source through textureLod, so the
            // clamped copy needs the same mip chain the original carries.
            sunClamped->generateMipmaps = texture->generateMipmaps;
            sunClamped->anisotropy = texture->anisotropy;
            sunClamped->needsUpdate();
        }
    }

    auto* currentRenderTarget = renderer.getRenderTarget();
    const auto version = texture->version();
    auto pmrem = pmremGenerator->fromEquirectangular(*texture, sunClamped.get());
    renderer.setRenderTarget(currentRenderTarget);

    auto* result = pmrem->texture.get();
    // Replaces the entry of an earlier version, and frees what it held.
    pmrems[texture] = PmremEntry{std::move(pmrem), sun, version};
    watch(texture);
    // The clamped copy is prefilter scratch — a second full-res RGBA32F upload
    // for the life of the env otherwise. Letting it die here disposes the GL
    // texture (Texture's destructor dispatches "dispose").
    return result;
}

Texture* GLCubeMaps::getBackgroundPMREM(Texture* texture) {

    auto* cube = dynamic_cast<CubeTexture*>(texture);
    if (!cube) return getPMREM(texture);

    if (const auto it = cubePmrems.find(texture); it != cubePmrems.end() && it->second.version == texture->version()) {
        return it->second.target->texture.get();
    }

    if (!pmremGenerator) {
        pmremGenerator = std::make_unique<GLPMREM>(renderer);
    }

    // 256 per face -> a 1024x512 equirect, the size fromEquirectangular's
    // prefilter is tuned for. The loaded-cube mirror is undone here, so the
    // atlas is in the same world frame as every other PMREM.
    auto* currentRenderTarget = renderer.getRenderTarget();
    const auto version = texture->version();
    auto equirect = pmremGenerator->cubeToEquirect(*cube, 256, 0.f, cube->_needsFlipEnvMap);
    auto pmrem = pmremGenerator->fromEquirectangular(*equirect->texture);
    renderer.setRenderTarget(currentRenderTarget);

    auto* result = pmrem->texture.get();
    cubePmrems[texture] = CubePmremEntry{std::move(pmrem), version};
    watch(texture);
    return result;
}

const EnvSunExtract* GLCubeMaps::envSun(Texture* texture) const {

    if (!texture) return nullptr;
    const auto it = pmrems.find(texture);
    if (it == pmrems.end() || !it->second.sun.found) return nullptr;
    return &it->second.sun;
}

void GLCubeMaps::disposePMREMs() {

    pmrems.clear();
    cubePmrems.clear();
}

void GLCubeMaps::dispose() {

    unwatchAll();
    cubemaps.clear();
    pmrems.clear();
    cubePmrems.clear();
    pmremGenerator.reset();
}
