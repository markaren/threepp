// https://github.com/mrdoob/three.js/blob/r129/src/loaders/ObjectLoader.js
// https://github.com/mrdoob/three.js/blob/r129/src/loaders/MaterialLoader.js
// https://github.com/mrdoob/three.js/blob/r129/src/loaders/BufferGeometryLoader.js

// The document's resource tables - images, textures, materials, geometries and
// animations - built before ObjectLoader.cpp assembles the object tree from them.
// A translation unit of its own because it instantiates nlohmann::json and the
// standard containers over a different set of types than the object tree does:
// as one file the two came to more sections than a MinGW Debug object can hold.

#include "ObjectJsonParse.hpp"

#include "threepp/animation/AnimationClip.hpp"
#include "threepp/animation/tracks/BooleanKeyframeTrack.hpp"
#include "threepp/animation/tracks/ColorKeyframeTrack.hpp"
#include "threepp/animation/tracks/NumberKeyframeTrack.hpp"
#include "threepp/animation/tracks/QuaternionKeyframeTrack.hpp"
#include "threepp/animation/tracks/StringKeyframeTrack.hpp"
#include "threepp/animation/tracks/VectorKeyframeTrack.hpp"
#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/extras/DataUtils.hpp"
#include "threepp/geometries/geometries.hpp"
#include "threepp/geometries/LatheGeometry.hpp"
#include "threepp/geometries/OctahedronGeometry.hpp"
#include "threepp/geometries/PolyhedronGeometry.hpp"
#include "threepp/geometries/TorusKnotGeometry.hpp"
#include "threepp/lights/lights.hpp"
#include "threepp/loaders/AssetSource.hpp"
#include "threepp/loaders/SogLoader.hpp"
#include "threepp/loaders/SplatLoader.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/splats/SplatLod.hpp"
#include "threepp/loaders/DDSLoader.hpp"
#include "threepp/loaders/EXRLoader.hpp"
#include "threepp/loaders/HdrTexture.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/loaders/RGBELoader.hpp"
#include "threepp/loaders/ModelLoader.hpp"
#include "threepp/loaders/URDFLoader.hpp"
#include "threepp/loaders/Xacro.hpp"
#include "threepp/materials/materials.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/materials/MeshDepthMaterial.hpp"
#include "threepp/materials/MeshMatcapMaterial.hpp"
#include "threepp/materials/MeshToonMaterial.hpp"
#include "threepp/materials/RawShaderMaterial.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Robot.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/CubeTexture.hpp"
#include "threepp/textures/DataTexture3D.hpp"

#include "ObjectJsonConstants.hpp"
#include "threepp/utils/Base64.hpp"
#include "threepp/utils/TypeCast.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>

using json = nlohmann::json;
namespace fs = std::filesystem;
using namespace threepp;
using namespace threepp::objectjson;

namespace {

    // The bytes of one `url`/`byteOffset`/`byteLength` window, or nothing.
    //
    // Every bound is checked against the section that was actually loaded, not
    // against what the JSON claims about it: a document and its sections can
    // disagree — an archive edited by hand, a truncated file, a document paired
    // with the wrong buffers — and a memcpy that trusts the JSON reads whatever
    // happens to follow in memory.
    const unsigned char* binaryWindow(const json& j, std::size_t elementSize, int itemSize,
                                      BufferCache& buffers, Warnings& warnings, std::size_t& count) {

        const auto url = value<std::string>(j, "url", "");
        const auto* section = buffers.get(url, warnings);
        if (!section) return nullptr;

        const auto offset = value<std::uint64_t>(j, "byteOffset", 0);
        const auto length = value<std::uint64_t>(j, "byteLength", 0);

        // Subtraction rather than offset + length, so a length near the 64-bit
        // ceiling cannot wrap the comparison.
        if (offset > section->size() || length > section->size() - offset) {

            warnings.add("attribute claims " + std::to_string(length) + " bytes at offset " +
                         std::to_string(offset) + " of '" + url + "', which is " +
                         std::to_string(section->size()) + " bytes - skipped");
            return nullptr;
        }

        if (elementSize == 0 || length % elementSize != 0 ||
            itemSize <= 0 || (length / elementSize) % static_cast<std::uint64_t>(itemSize) != 0) {

            warnings.add("attribute of " + std::to_string(length) + " bytes in '" + url +
                         "' is not a whole number of " + std::to_string(itemSize) +
                         "-component items - skipped");
            return nullptr;
        }

        count = static_cast<std::size_t>(length / elementSize);

        return section->data() + offset;
    }

    template<class T>
    std::optional<std::vector<T>> readBinaryArray(const json& j, int itemSize,
                                                  BufferCache& buffers, Warnings& warnings) {

        std::size_t count = 0;
        const auto* first = binaryWindow(j, sizeof(T), itemSize, buffers, warnings, count);
        if (!first) return std::nullopt;

        std::vector<T> out(count);
        // memcpy rather than a typed pointer cast: the section is a byte array
        // whose alignment is whatever the allocator gave it, and the offsets are
        // only padded to 4.
        if (count > 0) std::memcpy(out.data(), first, count * sizeof(T));

        return out;
    }

    // -------------------------------------------------------------- images

    // A float .hdr or .exr and a compressed .dds go to their own loaders, chosen
    // by the bytes' magic number (a data URI or an archive member has no name to
    // trust): ImageLoader would make 8 bits of every one of them, under the
    // float type the texture entry restores beside it.
    enum class Encoding { Rgbe, Exr, Dds, Other };

    Encoding encodingOf(const unsigned char* data, std::size_t size) {

        const auto startsWith = [&](std::string_view magic) {
            return size >= magic.size() && std::memcmp(data, magic.data(), magic.size()) == 0;
        };
        if (startsWith("#?RADIANCE") || startsWith("#?RGBE")) return Encoding::Rgbe;
        if (startsWith("\x76\x2f\x31\x01")) return Encoding::Exr;
        if (startsWith("DDS ")) return Encoding::Dds;
        return Encoding::Other;
    }

    Encoding encodingOf(const fs::path& path) {

        std::ifstream in(path, std::ios::binary);
        char head[16]{};
        in.read(head, sizeof(head));
        return encodingOf(reinterpret_cast<const unsigned char*>(head), static_cast<std::size_t>(in.gcount()));
    }

    // The extension a data URI's bytes are kept under, for the formats a save
    // writes into one; empty for any other.
    std::string extensionOf(const std::vector<unsigned char>& bytes) {

        static constexpr unsigned char png[] = {0x89, 'P', 'N', 'G'};
        static constexpr unsigned char jpeg[] = {0xFF, 0xD8, 0xFF};
        if (bytes.size() >= sizeof(png) && std::memcmp(bytes.data(), png, sizeof(png)) == 0) return ".png";
        if (bytes.size() >= sizeof(jpeg) && std::memcmp(bytes.data(), jpeg, sizeof(jpeg)) == 0) return ".jpg";
        switch (encodingOf(bytes.data(), bytes.size())) {
            case Encoding::Rgbe: return ".hdr";
            case Encoding::Exr: return ".exr";
            case Encoding::Dds: return ".dds";
            default: return {};
        }
    }

    // The HDR loaders always hand back RGBA. An image saved with fewer
    // channels (an EXR the exporter wrote for a one- to three-channel float
    // texture) gets back the ones it had.
    bool takeImages(DocumentImage& out, const std::shared_ptr<Texture>& texture, int channels) {

        if (!texture || texture->images().empty()) return false;
        for (auto& image : texture->images()) {
            if (image.isFloat() && image.channels() == 4 && channels >= 1 && channels < 4) {
                const auto& rgba = image.data<float>();
                std::vector<float> kept;
                kept.reserve(rgba.size() / 4 * static_cast<std::size_t>(channels));
                for (std::size_t i = 0; i < rgba.size(); i += 4) kept.insert(kept.end(), rgba.begin() + i, rgba.begin() + i + channels);
                image.setData(std::move(kept));
            }
            out.images.push_back(std::move(image));
        }
        for (auto& level : texture->mipmaps()) out.mipmaps.push_back(std::move(level));
        return true;
    }

    bool takeImage(DocumentImage& out, std::optional<Image> image) {

        if (!image) return false;
        out.images.push_back(std::move(*image));
        return true;
    }

    bool decodeBytes(DocumentImage& out, const std::vector<unsigned char>& bytes, int channels, bool flipY) {

        switch (encodingOf(bytes.data(), bytes.size())) {
            case Encoding::Rgbe: return takeImages(out, detail::loadRgbeFromMemory(bytes, flipY), channels);
            case Encoding::Exr: return takeImages(out, EXRLoader().loadFromMemory(bytes, {}, flipY), channels);
            case Encoding::Dds: return takeImages(out, DDSLoader().loadFromMemory(bytes, flipY), channels);
            default: return takeImage(out, ImageLoader().load(bytes, channels, flipY));
        }
    }

    bool decodeFile(DocumentImage& out, const fs::path& path, int channels, bool flipY) {

        switch (encodingOf(path)) {
            case Encoding::Rgbe: return takeImages(out, RGBELoader().load(path, flipY), channels);
            case Encoding::Exr: return takeImages(out, EXRLoader().load(path, flipY), channels);
            case Encoding::Dds: return takeImages(out, DDSLoader().load(path, flipY), channels);
            default: return takeImage(out, ImageLoader().load(path, channels, flipY));
        }
    }

    // The two `url` forms are two different contracts, and they do not want the same row order.
    //
    //   data URI   ObjectExporter::writeImage emitted the texture's rows VERBATIM, and
    //              writeTexture declares `flipY: false` beside them - the bytes are already in
    //              final order. Flipping here would invert every embedded texture in every
    //              document ever saved.
    //   file path  ImageStorage::Reference stores the path the texture was ORIGINALLY loaded
    //              from. Re-reading it is an import, and every importer in the tree
    //              (TextureLoader, ImageLoader, RGBELoader, EXRLoader) defaults flipY = true.
    //              Decoding it with false hands back the opposite of the texture that was saved.
    //
    // Both used to pass `false`, so a Reference-mode save came back with every texture upside
    // down - and so did any document referencing an image by path, which is how an environment
    // map is most naturally written.
    //
    // An explicit `flipY` on the image entry overrides either default (and in a
    // document three.js wrote, the texture's own does) — which is
    // how the archive says which of the two it holds. A member copied out of the
    // texture's source file is an import and takes the path default (true); one
    // the exporter had to re-encode carries flipY: false beside it, because
    // those rows went in verbatim.
    DocumentImage decodeImage(const json& url, int channels, std::optional<bool> flipOverride,
                              const DocumentSource& source) {

        DocumentImage out;

        // Where a single image came from is kept with it, so the next save
        // references the same file or stores the same bytes instead of a PNG
        // re-encoded from the pixels. A cube map's six faces have no one source.
        const bool single = url.is_string();

        const auto decodeOne = [&](const std::string& u) {
            if (u.rfind("data:", 0) == 0) {
                auto bytes = utils::decodeDataUri(u);
                if (!bytes) return;
                const bool flipY = flipOverride.value_or(false);
                if (!decodeBytes(out, *bytes, channels, flipY) || !single) return;
                if (auto extension = extensionOf(*bytes); !extension.empty()) {
                    out.encodedSource = {std::make_shared<const std::vector<unsigned char>>(std::move(*bytes)),
                                         std::move(extension), flipY};
                }
                return;
            }
            // Falls through to the path when the archive does not hold the
            // name: a document inside an archive may still reference a file
            // outside it, and that url means what it always meant.
            if (source.archive && source.archive->has(u)) {
                auto bytes = source.read(u);
                if (!bytes) return;
                const bool flipY = flipOverride.value_or(true);
                if (!decodeBytes(out, *bytes, channels, flipY) || !single) return;
                out.encodedSource = {std::make_shared<const std::vector<unsigned char>>(std::move(*bytes)),
                                     utils::pathToUtf8(utils::pathFromUtf8(u).extension()), flipY};
                return;
            }
            const auto path = source.resourcePath / utils::pathFromUtf8(u);
            if (decodeFile(out, path, channels, flipOverride.value_or(true)) && single) out.sourceFile = path;
        };

        if (url.is_array()) {
            for (const auto& entry : url) {
                if (!entry.is_string()) continue;
                decodeOne(entry.get<std::string>());
            }
        } else if (url.is_string()) {
            decodeOne(url.get<std::string>());
        }

        return out;
    }

    // The exporter puts this key on every texture. One without it is three.js's,
    // whose `flipY` asks for the rows to be turned; here the decode does that.
    bool writtenByThreeJs(const json& texture) {

        return !texture.contains("threeppColorSpace");
    }

    // The slices of a 3D texture are stored one below the other.
    bool splitSlices(DocumentImage& image, unsigned int depth) {

        for (auto& i : image.images) {
            if (i.isFloat() || i.isHalfFloat() || i.compressedFormat || i.height() % depth != 0) return false;
            i = Image(std::move(i.data()), i.width(), i.height() / depth, depth);
        }
        return true;
    }

    ColorSpace colorSpaceFromName(const std::string& name) {

        if (name == "srgb") return ColorSpace::sRGB;
        if (name == "srgb-linear") return ColorSpace::Linear;
        return ColorSpace::NoColorSpace;
    }

    // ----------------------------------------------------------- materials

    std::shared_ptr<Material> createMaterial(const std::string& type) {

        if (type == "MeshStandardMaterial") return MeshStandardMaterial::create();
        if (type == "MeshPhysicalMaterial") return MeshPhysicalMaterial::create();
        if (type == "MeshBasicMaterial") return MeshBasicMaterial::create();
        if (type == "MeshPhongMaterial") return MeshPhongMaterial::create();
        if (type == "MeshLambertMaterial") return MeshLambertMaterial::create();
        if (type == "MeshToonMaterial") return MeshToonMaterial::create();
        if (type == "MeshNormalMaterial") return MeshNormalMaterial::create();
        if (type == "MeshDepthMaterial") return MeshDepthMaterial::create();
        if (type == "MeshMatcapMaterial") return MeshMatcapMaterial::create();
        if (type == "LineBasicMaterial") return LineBasicMaterial::create();
        if (type == "LineDashedMaterial") return LineDashedMaterial::create();
        if (type == "PointsMaterial") return PointsMaterial::create();
        if (type == "SpriteMaterial") return SpriteMaterial::create();
        if (type == "ShadowMaterial") return ShadowMaterial::create();
        if (type == "ShaderMaterial") return ShaderMaterial::create();
        if (type == "RawShaderMaterial") return RawShaderMaterial::create();

        return nullptr;
    }

    std::shared_ptr<Texture> lookupTexture(const json& j, const char* key, const TextureMap& textures, Warnings& warnings) {

        if (!j.contains(key) || !j[key].is_string()) return nullptr;

        const auto it = textures.find(j[key].get<std::string>());
        if (it == textures.end()) {
            warnings.add("undefined texture '" + j[key].get<std::string>() + "'");
            return nullptr;
        }
        return it->second;
    }

    // Builds the setValues() payload, restricted to the keys the concrete
    // material actually understands (probed through the capability mixins), so
    // three.js documents carrying keys threepp lacks stay silent.
    std::unordered_map<std::string, MaterialValue> collectMaterialValues(
            Material& material, const json& j, const TextureMap& textures, Warnings& warnings) {

        std::unordered_map<std::string, MaterialValue> values;

        const auto setFloat = [&](const char* key) {
            if (j.contains(key) && j[key].is_number()) values[key] = j[key].get<float>();
        };
        const auto setBool = [&](const char* key) {
            if (j.contains(key) && j[key].is_boolean()) values[key] = j[key].get<bool>();
        };
        const auto setColor = [&](const char* key) {
            if (j.contains(key) && j[key].is_number()) values[key] = colorFrom(j, key);
        };
        const auto setVector2 = [&](const char* key) {
            if (j.contains(key)) values[key] = vector2From(j[key], {1, 1});
        };
        const auto setTexture = [&](const char* key) {
            if (auto texture = lookupTexture(j, key, textures, warnings)) values[key] = texture;
        };

        if (utils::typeCast<MaterialWithColor>(&material)) setColor("color");
        if (utils::typeCast<MaterialWithRoughness>(&material)) {
            setFloat("roughness");
            setTexture("roughnessMap");
        }
        if (utils::typeCast<MaterialWithMetalness>(&material)) {
            setFloat("metalness");
            setTexture("metalnessMap");
        }
        if (utils::typeCast<MaterialWithSheen>(&material)) {
            setColor("sheenColor");
            setFloat("sheenRoughness");
        }
        if (utils::typeCast<MaterialWithEmissive>(&material)) {
            setColor("emissive");
            setFloat("emissiveIntensity");
            setTexture("emissiveMap");
        }
        if (utils::typeCast<MaterialWithSpecular>(&material)) {
            setColor("specular");
            setFloat("shininess");
        }
        if (utils::typeCast<MaterialWithClearcoat>(&material)) {
            setFloat("clearcoat");
            setFloat("clearcoatRoughness");
            setTexture("clearcoatMap");
            setTexture("clearcoatRoughnessMap");
            setTexture("clearcoatNormalMap");
            if (j.contains("clearcoatNormalScale")) setVector2("clearcoatNormalScale");
        }
        if (utils::typeCast<MaterialWithTransmission>(&material)) {
            setFloat("transmission");
            setFloat("ior");
            setFloat("dispersion");
            setTexture("transmissionMap");
        }
        if (utils::typeCast<MaterialWithThickness>(&material)) {
            setFloat("thickness");
            setTexture("thicknessMap");
        }
        if (utils::typeCast<MaterialWithAttenuation>(&material)) {
            setFloat("attenuationDistance");
            setColor("attenuationColor");
            setFloat("scatterDistance");
            setColor("scatterColor");
        }
        if (utils::typeCast<MaterialWithIridescence>(&material)) {
            setFloat("iridescence");
            setFloat("iridescenceIOR");
            setFloat("iridescenceThicknessNm");
        }
        if (utils::typeCast<MaterialWithPbrSpecular>(&material)) {
            setFloat("specularIntensity");
            setColor("specularColor");
        }
        if (utils::typeCast<MaterialWithMap>(&material)) setTexture("map");
        if (utils::typeCast<MaterialWithMatCap>(&material)) setTexture("matcap");
        if (utils::typeCast<MaterialWithAlphaMap>(&material)) setTexture("alphaMap");
        if (utils::typeCast<MaterialWithLightMap>(&material)) {
            setTexture("lightMap");
            setFloat("lightMapIntensity");
        }
        if (utils::typeCast<MaterialWithAoMap>(&material)) {
            setTexture("aoMap");
            setFloat("aoMapIntensity");
        }
        if (utils::typeCast<MaterialWithBumpMap>(&material)) {
            setTexture("bumpMap");
            setFloat("bumpScale");
        }
        if (utils::typeCast<MaterialWithNormalMap>(&material)) {
            setTexture("normalMap");
            if (j.contains("normalMapType")) values["normalMapType"] = static_cast<NormalMapType>(j["normalMapType"].get<int>());
            if (j.contains("normalScale")) setVector2("normalScale");
        }
        if (utils::typeCast<MaterialWithDisplacementMap>(&material)) {
            setTexture("displacementMap");
            setFloat("displacementScale");
            setFloat("displacementBias");
        }
        if (utils::typeCast<MaterialWithSpecularMap>(&material)) setTexture("specularMap");
        if (utils::typeCast<MaterialWithEnvMap>(&material)) {
            setTexture("envMap");
            setFloat("envMapIntensity");
        }
        if (utils::typeCast<MaterialWithReflectivity>(&material)) setFloat("reflectivity");
        if (utils::typeCast<MaterialWithRefractionRatio>(&material)) setFloat("refractionRatio");
        if (utils::typeCast<MaterialWithCombine>(&material) && j.contains("combine")) {
            values["combine"] = static_cast<CombineOperation>(j["combine"].get<int>());
        }
        if (utils::typeCast<MaterialWithGradientMap>(&material)) setTexture("gradientMap");
        if (utils::typeCast<MaterialWithSize>(&material)) {
            setFloat("size");
            setBool("sizeAttenuation");
        }
        if (utils::typeCast<MaterialWithLineWidth>(&material)) setFloat("linewidth");
        if (utils::typeCast<LineDashedMaterial>(&material)) {
            setFloat("dashSize");
            setFloat("gapSize");
            setFloat("scale");
        }
        if (utils::typeCast<MaterialWithRotation>(&material)) setFloat("rotation");
        if (utils::typeCast<MaterialWithWireframe>(&material)) {
            setBool("wireframe");
            setFloat("wireframeLinewidth");
        }
        if (utils::typeCast<MaterialWithFlatShading>(&material)) setBool("flatShading");
        if (utils::typeCast<MaterialWithVertexTangents>(&material)) setBool("vertexTangents");
        if (utils::typeCast<MaterialWithDepthPacking>(&material) && j.contains("depthPacking")) {
            values["depthPacking"] = static_cast<DepthPacking>(j["depthPacking"].get<int>());
        }
        if (utils::typeCast<MaterialWithClipping>(&material)) setBool("clipping");
        if (utils::typeCast<MaterialWithLights>(&material)) setBool("lights");
        if (utils::typeCast<ShaderMaterial>(&material)) {
            if (j.contains("vertexShader")) values["vertexShader"] = j["vertexShader"].get<std::string>();
            if (j.contains("fragmentShader")) values["fragmentShader"] = j["fragmentShader"].get<std::string>();
        }

        // ---- base Material state (present on every subclass)
        setBool("fog");
        setBool("vertexColors");
        setFloat("opacity");
        setBool("transparent");
        setBool("depthTest");
        setBool("depthWrite");
        setBool("colorWrite");
        setBool("stencilWrite");
        setBool("polygonOffset");
        setFloat("polygonOffsetFactor");
        setFloat("polygonOffsetUnits");
        setBool("dithering");
        setFloat("alphaTest");
        setBool("alphaToCoverage");
        setBool("alphaHash");
        setBool("forceSinglePass");
        setBool("premultipliedAlpha");
        setBool("visible");
        setBool("toneMapped");

        if (j.contains("blending")) values["blending"] = static_cast<Blending>(j["blending"].get<int>());
        if (j.contains("side")) values["side"] = static_cast<Side>(j["side"].get<int>());
        if (j.contains("shadowSide")) values["shadowSide"] = static_cast<Side>(j["shadowSide"].get<int>());
        if (j.contains("blendSrc")) values["blendSrc"] = static_cast<BlendFactor>(j["blendSrc"].get<int>());
        if (j.contains("blendDst")) values["blendDst"] = static_cast<BlendFactor>(j["blendDst"].get<int>());
        if (j.contains("blendEquation")) values["blendEquation"] = static_cast<BlendEquation>(j["blendEquation"].get<int>());
        if (j.contains("blendSrcAlpha") && !j["blendSrcAlpha"].is_null()) values["blendSrcAlpha"] = static_cast<BlendFactor>(j["blendSrcAlpha"].get<int>());
        if (j.contains("blendDstAlpha") && !j["blendDstAlpha"].is_null()) values["blendDstAlpha"] = static_cast<BlendFactor>(j["blendDstAlpha"].get<int>());
        if (j.contains("blendEquationAlpha") && !j["blendEquationAlpha"].is_null()) values["blendEquationAlpha"] = static_cast<BlendEquation>(j["blendEquationAlpha"].get<int>());
        if (j.contains("depthFunc")) values["depthFunc"] = static_cast<DepthFunc>(j["depthFunc"].get<int>());
        if (j.contains("stencilWriteMask")) values["stencilWriteMask"] = j["stencilWriteMask"].get<int>();
        if (j.contains("stencilRef")) values["stencilRef"] = j["stencilRef"].get<int>();
        if (j.contains("stencilFuncMask")) values["stencilFuncMask"] = j["stencilFuncMask"].get<int>();
        if (j.contains("stencilFunc")) values["stencilFunc"] = static_cast<StencilFunc>(j["stencilFunc"].get<int>());
        if (j.contains("stencilFail")) values["stencilFail"] = static_cast<StencilOp>(j["stencilFail"].get<int>());
        if (j.contains("stencilZFail")) values["stencilZFail"] = static_cast<StencilOp>(j["stencilZFail"].get<int>());
        if (j.contains("stencilZPass")) values["stencilZPass"] = static_cast<StencilOp>(j["stencilZPass"].get<int>());

        return values;
    }

    // The threepp-only material fields (see the matching writer in
    // ObjectExporter). These have no three.js key and no setValue() entry, so
    // they are applied straight onto the object rather than through setValues().
    void applyThreeppMaterialExtensions(
            Material& material, const json& j, const TextureMap& textures, Warnings& warnings) {

        const auto getFloat = [&](const char* key, float& target) {
            if (j.contains(key) && j[key].is_number()) target = j[key].get<float>();
        };
        const auto getTexture = [&](const char* key, std::shared_ptr<Texture>& target) {
            if (auto texture = lookupTexture(j, key, textures, warnings)) target = texture;
        };

        if (j.contains("threeppTextureAnimatedHint") && j["threeppTextureAnimatedHint"].is_boolean()) {
            material.textureAnimatedHint = j["threeppTextureAnimatedHint"].get<bool>();
        }

        if (auto* m = utils::typeCast<MaterialWithDetailMap>(&material)) {
            getTexture("threeppDetailMap", m->detailMap);
            getFloat("threeppDetailRepeat", m->detailRepeat);
            getFloat("threeppDetailStrength", m->detailStrength);
            getTexture("threeppDetailNormalMap", m->detailNormalMap);
            getFloat("threeppDetailNormalScale", m->detailNormalScale);
            getFloat("threeppDetailRoughStrength", m->detailRoughStrength);
        }

        // Three.js r129 keys, but with no setValue() entry on the concrete
        // materials — applied directly like the threepp-only fields above.
        if (auto* m = utils::typeCast<MaterialWithMorphTargets>(&material)) {
            if (j.contains("morphTargets") && j["morphTargets"].is_boolean()) m->morphTargets = j["morphTargets"].get<bool>();
            if (j.contains("morphNormals") && j["morphNormals"].is_boolean()) m->morphNormals = j["morphNormals"].get<bool>();
        }

        if (auto* m = utils::typeCast<MaterialWithTerrainMaps>(&material)) {
            getTexture("threeppTerrainWeightMap", m->terrainWeightMap);
            getTexture("threeppTerrainNormalMap", m->terrainNormalMap);
            for (int i = 0; i < MaterialWithTerrainMaps::kTerrainBands; i++) {
                const auto suffix = std::to_string(i);
                getTexture(("threeppTerrainBandAlbedo" + suffix).c_str(), m->terrainBandAlbedo[i]);
                getTexture(("threeppTerrainBandNormalRough" + suffix).c_str(), m->terrainBandNormalRough[i]);
            }
            const auto getFloats = [&](const char* key, auto& target) {
                if (!j.contains(key) || !j[key].is_array()) return;
                const auto& arr = j[key];
                for (size_t i = 0; i < target.size() && i < arr.size(); i++) {
                    if (arr[i].is_number()) target[i] = arr[i].get<float>();
                }
            };
            getFloats("threeppTerrainBandRepeat", m->terrainBandRepeat);
            getFloats("threeppTerrainBandRoughness", m->terrainBandRoughness);
            getFloat("threeppTerrainBandStrength", m->terrainBandStrength);
            getFloat("threeppTerrainBandNormalScale", m->terrainBandNormalScale);
            getFloat("threeppTerrainBandRoughStrength", m->terrainBandRoughStrength);
            getFloat("threeppTerrainHeightBlend", m->terrainHeightBlend);
            if (j.contains("threeppTerrainBandFarTint") && j["threeppTerrainBandFarTint"].is_array()) {
                const auto& arr = j["threeppTerrainBandFarTint"];// r, g, b per band
                for (size_t i = 0; i < m->terrainBandFarTint.size() && 3 * i + 2 < arr.size(); i++) {
                    if (!arr[3 * i].is_number() || !arr[3 * i + 1].is_number() || !arr[3 * i + 2].is_number()) continue;
                    auto& c = m->terrainBandFarTint[i];
                    c.r = arr[3 * i].get<float>();
                    c.g = arr[3 * i + 1].get<float>();
                    c.b = arr[3 * i + 2].get<float>();
                }
            }
            getFloat("threeppTerrainFarStart", m->terrainFarStart);
            getFloat("threeppTerrainFarEnd", m->terrainFarEnd);
        }
        if (auto* m = utils::typeCast<MaterialWithTranslucency>(&material)) {
            getFloat("threeppTranslucency", m->translucency);
            if (j.contains("threeppTranslucencyColor") && j["threeppTranslucencyColor"].is_number()) {
                m->translucencyColor.copy(colorFrom(j, "threeppTranslucencyColor"));
            }
        }
        if (auto* m = utils::typeCast<MaterialWithHair>(&material)) getFloat("threeppHair", m->hair);
        if (auto* m = utils::typeCast<MaterialWithSkin>(&material)) {
            getFloat("threeppSkin", m->skin);
            getFloat("threeppSkinScatter", m->skinScatter);
        }
        if (auto* m = utils::typeCast<MaterialWithPlanarReflection>(&material)) {
            getFloat("threeppPlanarReflectionDistortion", m->planarReflectionDistortion);
        }

        if (j.contains("clippingPlanes") && j["clippingPlanes"].is_array()) {
            for (const auto& plane : j["clippingPlanes"]) {
                if (!plane.contains("normal") || plane["normal"].size() < 3) continue;
                const auto& n = plane["normal"];
                material.clippingPlanes.emplace_back(Vector3(numberFrom(n[0]), numberFrom(n[1]), numberFrom(n[2])),
                                                     value(plane, "constant", 0.f));
            }
        }
        material.clipIntersection = value(j, "clipIntersection", material.clipIntersection);
        material.clipShadows = value(j, "clipShadows", material.clipShadows);
    }

    // ---------------------------------------------------------- geometries

    template<class T>
    std::shared_ptr<BufferAttribute> makeAttribute(const json& array, int itemSize, bool normalized) {

        if constexpr (std::is_same_v<T, float>) {
            return TypedBufferAttribute<T>::create(floatsFrom(array), itemSize, normalized);
        } else {
            return TypedBufferAttribute<T>::create(array.get<std::vector<T>>(), itemSize, normalized);
        }
    }

    // The `url` form: the numbers are in a binary section instead of the JSON.
    // Additive to the format and to nothing else — the entry still carries its
    // type, itemSize and normalized flag, so what comes back is the attribute
    // the array form would have produced, read with a memcpy rather than a
    // parse. A window that does not check out yields no attribute at all, which
    // the caller reports and skips.
    template<class T>
    std::shared_ptr<BufferAttribute> makeBinaryAttribute(const json& j, int itemSize, bool normalized,
                                                         BufferCache& buffers, Warnings& warnings) {

        auto array = readBinaryArray<T>(j, itemSize, buffers, warnings);
        if (!array) return nullptr;

        return TypedBufferAttribute<T>::create(std::move(*array), itemSize, normalized);
    }

    // three.js typed-array name -> threepp TypedBufferAttribute. Six of the names
    // map exactly onto an AttributeType, so a narrowed attribute round-trips with
    // its stored integers bit-identical and its `normalized` flag intact. The two
    // names with no threepp counterpart are widened, each with a warning.
    std::shared_ptr<BufferAttribute> parseAttribute(const json& j, BufferCache& buffers, Warnings& warnings) {

        const auto type = value<std::string>(j, "type", "Float32Array");
        const int itemSize = value(j, "itemSize", 1);
        const bool normalized = value(j, "normalized", false);

        if (itemSize < 1) {
            warnings.add("attribute with an item size of " + std::to_string(itemSize) + " - skipped");
            return nullptr;
        }

        // Only the six types with an exact threepp counterpart can be read
        // straight out of a section; the two that are widened (Float64Array,
        // Int32Array) have no binary form because nothing writes one.
        if (!j.contains("array") && j.contains("url")) {

            std::shared_ptr<BufferAttribute> binary;

            if (type == "Float32Array") {
                binary = makeBinaryAttribute<float>(j, itemSize, normalized, buffers, warnings);
            } else if (type == "Uint32Array") {
                binary = makeBinaryAttribute<unsigned int>(j, itemSize, normalized, buffers, warnings);
            } else if (type == "Uint16Array") {
                binary = makeBinaryAttribute<std::uint16_t>(j, itemSize, normalized, buffers, warnings);
            } else if (type == "Int16Array") {
                binary = makeBinaryAttribute<std::int16_t>(j, itemSize, normalized, buffers, warnings);
            } else if (type == "Uint8Array" || type == "Uint8ClampedArray") {
                binary = makeBinaryAttribute<std::uint8_t>(j, itemSize, normalized, buffers, warnings);
            } else if (type == "Int8Array") {
                binary = makeBinaryAttribute<std::int8_t>(j, itemSize, normalized, buffers, warnings);
            } else {
                warnings.add("attribute type '" + type + "' has no binary form - skipped");
                return nullptr;
            }

            if (binary && j.contains("usage")) {
                binary->setUsage(static_cast<DrawUsage>(j["usage"].get<int>()));
            }

            return binary;
        }

        if (!j.contains("array")) return nullptr;
        const auto& array = j["array"];

        std::shared_ptr<BufferAttribute> attribute;

        if (type == "Float32Array") {
            attribute = makeAttribute<float>(array, itemSize, normalized);
        } else if (type == "Uint32Array") {
            attribute = makeAttribute<unsigned int>(array, itemSize, normalized);
        } else if (type == "Uint16Array") {
            attribute = makeAttribute<std::uint16_t>(array, itemSize, normalized);
        } else if (type == "Int16Array") {
            attribute = makeAttribute<std::int16_t>(array, itemSize, normalized);
        } else if (type == "Uint8Array" || type == "Uint8ClampedArray") {
            // Uint8ClampedArray differs from Uint8Array only in how JS coerces
            // out-of-range writes; the stored bytes are identical, so this is exact.
            attribute = makeAttribute<std::uint8_t>(array, itemSize, normalized);
        } else if (type == "Int8Array") {
            attribute = makeAttribute<std::int8_t>(array, itemSize, normalized);

        } else if (type == "Float64Array") {
            // No 64-bit attribute type in threepp. Float32 is the least-lossy
            // target: it keeps sign and magnitude, losing only mantissa bits.
            warnings.add("attribute type 'Float64Array' has no threepp counterpart - "
                         "narrowed to Float32Array (double-precision mantissa bits are lost)");
            attribute = makeAttribute<float>(array, itemSize, normalized);

        } else if (type == "Int32Array") {
            // No signed 32-bit attribute type. Two candidate widenings, neither
            // lossless in general, so pick per data: UInt32 keeps all 32 bits but
            // misreads negatives, Float32 keeps the sign but is only exact to 2^24.
            const auto values = array.get<std::vector<std::int64_t>>();
            const bool anyNegative = std::any_of(values.begin(), values.end(),
                                                 [](std::int64_t v) { return v < 0; });

            if (!anyNegative) {
                warnings.add("attribute type 'Int32Array' has no threepp counterpart - "
                             "stored as Uint32Array (bit-exact: no negative values present)");
                std::vector<unsigned int> widened;
                widened.reserve(values.size());
                for (const auto v : values) widened.push_back(static_cast<unsigned int>(v));
                attribute = IntBufferAttribute::create(std::move(widened), itemSize, normalized);
            } else {
                warnings.add("attribute type 'Int32Array' has no threepp counterpart and carries "
                             "negative values - converted to Float32Array (exact for magnitudes "
                             "up to 2^24, beyond which precision is lost)");
                std::vector<float> widened;
                widened.reserve(values.size());
                for (const auto v : values) widened.push_back(static_cast<float>(v));
                attribute = FloatBufferAttribute::create(std::move(widened), itemSize, normalized);
            }

        } else {
            warnings.add("unknown attribute array type '" + type + "' - read as Float32Array");
            attribute = makeAttribute<float>(array, itemSize, normalized);
        }

        if (j.contains("usage")) attribute->setUsage(static_cast<DrawUsage>(j["usage"].get<int>()));

        return attribute;
    }

    // The index in its binary form. Widened to uint32 whatever the section
    // holds, because BufferGeometry's index always is one host-side.
    std::optional<std::vector<unsigned int>> parseBinaryIndex(const json& j, BufferCache& buffers, Warnings& warnings) {

        const auto type = value<std::string>(j, "type", "Uint32Array");

        if (type == "Uint16Array") {

            auto narrow = readBinaryArray<std::uint16_t>(j, 1, buffers, warnings);
            if (!narrow) return std::nullopt;

            return std::vector<unsigned int>(narrow->begin(), narrow->end());
        }

        if (type != "Uint32Array") {

            warnings.add("index type '" + type + "' has no binary form - the geometry comes back unindexed");
            return std::nullopt;
        }

        return readBinaryArray<unsigned int>(j, 1, buffers, warnings);
    }

    std::shared_ptr<BufferGeometry> parseDataGeometry(const json& data, BufferCache& buffers, Warnings& warnings) {

        auto geometry = BufferGeometry::create();

        if (data.contains("attributes")) {
            for (auto it = data["attributes"].begin(); it != data["attributes"].end(); ++it) {
                if (auto attribute = parseAttribute(it.value(), buffers, warnings)) {
                    geometry->setAttribute(it.key(), attribute);
                }
            }
        }

        // Raycasts and the like read these once per vertex, without asking how
        // many there are.
        const auto* position = geometry->getAttribute("position");
        const int vertices = position ? position->count() : 0;
        for (const char* name : {"normal", "tangent", "uv", "uv2", "color", "skinIndex", "skinWeight"}) {
            const auto* attribute = geometry->getAttribute(name);
            if (!attribute || attribute->count() >= vertices) continue;
            warnings.add("attribute '" + std::string(name) + "' has " + std::to_string(attribute->count()) +
                         " items for " + std::to_string(vertices) + " vertices - skipped");
            geometry->deleteAttribute(name);
        }

        // BufferGeometry's index is always uint32 host-side, so a three.js
        // Uint16Array index widens here (lossless - indices are non-negative).
        if (data.contains("index")) {

            const auto& index = data["index"];
            std::optional<std::vector<unsigned int>> indices;
            if (index.contains("array")) {
                indices = index["array"].get<std::vector<unsigned int>>();
            } else if (index.contains("url")) {
                indices = parseBinaryIndex(index, buffers, warnings);
            }
            if (indices && position && !indices->empty()) {
                const auto last = *std::max_element(indices->begin(), indices->end());
                if (last >= static_cast<unsigned int>(vertices)) {
                    warnings.add("index names vertex " + std::to_string(last) + " of " + std::to_string(vertices) +
                                 " - the geometry comes back unindexed");
                    indices.reset();
                }
            }
            if (indices) geometry->setIndex(std::move(*indices));
        }

        if (data.contains("morphAttributes")) {
            for (auto it = data["morphAttributes"].begin(); it != data["morphAttributes"].end(); ++it) {
                auto* target = geometry->getOrCreateMorphAttribute(it.key());
                for (const auto& entry : it.value()) {
                    if (auto attribute = parseAttribute(entry, buffers, warnings)) target->push_back(attribute);
                }
                if (std::any_of(target->begin(), target->end(), [&](const auto& a) { return a->count() < vertices; })) {
                    warnings.add("a morph target of '" + it.key() + "' has too few items for " +
                                 std::to_string(vertices) + " vertices - skipped");
                    target->clear();
                }
            }
            geometry->morphTargetsRelative = value(data, "morphTargetsRelative", false);
        }

        if (data.contains("groups")) {
            for (const auto& g : data["groups"]) {
                geometry->addGroup(value(g, "start", 0), value(g, "count", 0),
                                   value(g, "materialIndex", 0u));
            }
        }

        if (data.contains("boundingSphere")) {
            const auto& bs = data["boundingSphere"];
            Vector3 center;
            if (bs.contains("center") && bs["center"].is_array() && bs["center"].size() >= 3) {
                center.set(numberFrom(bs["center"][0]), numberFrom(bs["center"][1]), numberFrom(bs["center"][2]));
            }
            const float radius = bs.contains("radius") ? numberFrom(bs["radius"]) : 0.f;
            // One with a NaN is left out, to be computed when it is asked for.
            if (!std::isnan(center.x + center.y + center.z + radius)) geometry->boundingSphere = Sphere(center, radius);
        }

        return geometry;
    }

    // A count of segments. A negative one, read as unsigned, asks for four
    // billion.
    unsigned int countFrom(const json& j, const char* key, unsigned int fallback) {

        const auto n = value<double>(j, key, fallback);
        if (!(n >= 0 && n <= std::numeric_limits<unsigned int>::max())) {
            throw std::runtime_error(std::string(key) + " is not a count");
        }
        return static_cast<unsigned int>(n);
    }

    std::shared_ptr<BufferGeometry> parametricGeometry(const std::string& type, const json& j) {

        if (type == "BoxGeometry") {
            return BoxGeometry::create(BoxGeometry::Params(
                    value(j, "width", 1.f), value(j, "height", 1.f), value(j, "depth", 1.f),
                    countFrom(j, "widthSegments", 1), countFrom(j, "heightSegments", 1), countFrom(j, "depthSegments", 1)));
        }
        if (type == "SphereGeometry") {
            return SphereGeometry::create(SphereGeometry::Params(
                    value(j, "radius", 1.f), countFrom(j, "widthSegments", 32), countFrom(j, "heightSegments", 16),
                    value(j, "phiStart", 0.f), value(j, "phiLength", math::TWO_PI),
                    value(j, "thetaStart", 0.f), value(j, "thetaLength", math::PI)));
        }
        if (type == "PlaneGeometry") {
            return PlaneGeometry::create(PlaneGeometry::Params(
                    value(j, "width", 1.f), value(j, "height", 1.f),
                    countFrom(j, "widthSegments", 1), countFrom(j, "heightSegments", 1)));
        }
        if (type == "CylinderGeometry") {
            return CylinderGeometry::create(CylinderGeometry::Params(
                    value(j, "radiusTop", 1.f), value(j, "radiusBottom", 1.f), value(j, "height", 1.f),
                    countFrom(j, "radialSegments", 16), countFrom(j, "heightSegments", 1), value(j, "openEnded", false),
                    value(j, "thetaStart", 0.f), value(j, "thetaLength", math::TWO_PI)));
        }
        if (type == "ConeGeometry") {
            return ConeGeometry::create(ConeGeometry::Params(
                    value(j, "radius", 1.f), value(j, "height", 1.f),
                    countFrom(j, "radialSegments", 16), countFrom(j, "heightSegments", 1), value(j, "openEnded", false),
                    value(j, "thetaStart", 0.f), value(j, "thetaLength", math::TWO_PI)));
        }
        if (type == "CircleGeometry") {
            return CircleGeometry::create(CircleGeometry::Params(
                    value(j, "radius", 1.f), countFrom(j, "segments", 16),
                    value(j, "thetaStart", 0.f), value(j, "thetaLength", math::TWO_PI)));
        }
        if (type == "RingGeometry") {
            return RingGeometry::create(RingGeometry::Params(
                    value(j, "innerRadius", 0.5f), value(j, "outerRadius", 1.f),
                    countFrom(j, "thetaSegments", 16), countFrom(j, "phiSegments", 1),
                    value(j, "thetaStart", 0.f), value(j, "thetaLength", math::TWO_PI)));
        }
        if (type == "TorusGeometry") {
            return TorusGeometry::create(TorusGeometry::Params(
                    value(j, "radius", 1.f), value(j, "tube", 0.4f),
                    countFrom(j, "radialSegments", 20), countFrom(j, "tubularSegments", 64),
                    value(j, "arc", math::TWO_PI)));
        }
        if (type == "TorusKnotGeometry") {
            return TorusKnotGeometry::create(TorusKnotGeometry::Params(
                    value(j, "radius", 1.f), value(j, "tube", 0.4f),
                    countFrom(j, "tubularSegments", 64), countFrom(j, "radialSegments", 16),
                    countFrom(j, "p", 2), countFrom(j, "q", 3)));
        }
        if (type == "CapsuleGeometry") {
            return CapsuleGeometry::create(CapsuleGeometry::Params(
                    value(j, "radius", 0.5f), value(j, "length", value(j, "height", 1.f)),// `height` in later three.js
                    countFrom(j, "capSegments", 8), countFrom(j, "radialSegments", 16)));
        }
        if (type == "IcosahedronGeometry") {
            return IcosahedronGeometry::create(value(j, "radius", 1.f), countFrom(j, "detail", 0));
        }
        if (type == "OctahedronGeometry") {
            return OctahedronGeometry::create(value(j, "radius", 1.f), countFrom(j, "detail", 0));
        }
        if (type == "LatheGeometry") {
            std::vector<Vector2> points;
            if (j.contains("points")) {
                for (const auto& p : j["points"]) {
                    if (p.is_array() && p.size() >= 2) {
                        points.emplace_back(p[0].get<float>(), p[1].get<float>());
                    } else if (p.is_object()) {
                        points.emplace_back(value(p, "x", 0.f), value(p, "y", 0.f));
                    }
                }
            }
            return LatheGeometry::create(LatheGeometry::Params(
                    points, countFrom(j, "segments", 12),
                    value(j, "phiStart", 0.f), value(j, "phiLength", math::TWO_PI)));
        }

        return nullptr;
    }

    // ----------------------------------------------------------- animations

    std::shared_ptr<KeyframeTrack> parseTrack(const json& j, Warnings& warnings) {

        const auto name = value<std::string>(j, "name", "");
        const auto type = value<std::string>(j, "type", "number");
        const auto times = j.contains("times") ? floatsFrom(j["times"]) : std::vector<float>{};
        const auto values = j.contains("values") ? floatsFrom(j["values"]) : std::vector<float>{};

        std::optional<Interpolation> interpolation;
        if (j.contains("interpolation")) interpolation = interpolationFromJson(j["interpolation"].get<int>());

        std::string lower;
        for (char c : type) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

        if (lower == "vector" || lower == "vector2" || lower == "vector3" || lower == "vector4") {
            return std::make_shared<VectorKeyframeTrack>(name, times, values, interpolation);
        }
        if (lower == "quaternion") {
            return std::make_shared<QuaternionKeyframeTrack>(name, times, values, interpolation);
        }
        if (lower == "color") {
            return std::make_shared<ColorKeyframeTrack>(name, times, values, interpolation);
        }
        if (lower == "bool" || lower == "boolean") {
            return std::make_shared<BooleanKeyframeTrack>(name, times, values);
        }
        if (lower == "string") {
            return std::make_shared<StringKeyframeTrack>(name, times, values);
        }
        if (lower == "scalar" || lower == "double" || lower == "float" || lower == "number" || lower == "integer") {
            return std::make_shared<NumberKeyframeTrack>(name, times, values, interpolation);
        }

        warnings.add("unsupported keyframe track type '" + type + "'");
        return nullptr;
    }

}// namespace

namespace threepp::objectjson {

    DocumentImage decodeImageBytes(const std::vector<unsigned char>& bytes, int channels, bool flipY) {

        DocumentImage out;
        decodeBytes(out, bytes, channels, flipY);
        return out;
    }

    std::shared_ptr<BufferGeometry> parseParametricGeometry(const std::string& type, const json& j) {

        return parametricGeometry(type, j);
    }

    ImageMap parseImages(const json& j, const json& textures, const DocumentSource& source, Warnings& warnings) {

        ImageMap images;
        if (!j.is_array()) return images;

        std::unordered_map<std::string, bool> flips;
        if (textures.is_array()) {
            for (const auto& t : textures) {
                if (!writtenByThreeJs(t) || !t.contains("image") || !t["image"].is_string()) continue;
                if (t.contains("flipY") && t["flipY"].is_boolean()) flips[t["image"].get<std::string>()] = t["flipY"].get<bool>();
            }
        }

        for (const auto& entry : j) {
            if (!entry.contains("uuid") || !entry.contains("url")) continue;

            int channels = value(entry, "threeppChannels", 4);
            if (channels < 1 || channels > 4) channels = 4;

            std::optional<bool> flipY;
            if (const auto it = flips.find(entry["uuid"].get<std::string>()); it != flips.end()) flipY = it->second;
            if (entry.contains("flipY") && entry["flipY"].is_boolean()) flipY = entry["flipY"].get<bool>();

            DocumentImage decoded;
            try {
                decoded = decodeImage(entry["url"], channels, flipY, source);
            } catch (const std::exception& e) {
                warnings.add("could not decode image '" + entry["uuid"].get<std::string>() + "': " + e.what());
                continue;
            }
            if (const auto depth = value(entry, "threeppDepth", 0u); depth > 0 && !splitSlices(decoded, depth)) {
                decoded.images.clear();
            }

            if (decoded.images.empty()) {
                warnings.add("could not decode image '" + entry["uuid"].get<std::string>() + "'");
                continue;
            }

            images[entry["uuid"].get<std::string>()] = std::move(decoded);
        }

        return images;
    }

    TextureMap parseTextures(const json& j, const ImageMap& images) {

        TextureMap textures;
        if (!j.is_array()) return textures;

        for (const auto& entry : j) {
            if (!entry.contains("uuid")) continue;

            const DocumentImage* image = nullptr;
            if (entry.contains("image")) {
                const auto it = images.find(entry["image"].get<std::string>());
                if (it != images.end()) image = &it->second;
            }
            std::vector<Image> imageData;
            if (image) imageData = image->images;

            std::shared_ptr<Texture> texture;
            if (imageData.size() == 6) {
                texture = CubeTexture::create(imageData);
            } else if (!imageData.empty() && imageData.front().depth() > 0) {
                const auto& volume = imageData.front();
                auto texture3D = DataTexture3D::create(volume.data(), volume.width(), volume.height(), volume.depth());
                if (entry.contains("threeppWrapR")) texture3D->wrapR = static_cast<TextureWrapping>(entry["threeppWrapR"].get<int>());
                texture = texture3D;
            } else {
                texture = Texture::create(imageData);
            }

            if (image) {
                texture->mipmaps() = image->mipmaps;
                texture->sourceFile = image->sourceFile;
                texture->encodedSource = image->encodedSource;
            }

            texture->setUuid(entry["uuid"].get<std::string>());
            texture->name = value<std::string>(entry, "name", "");

            if (entry.contains("mapping")) texture->mapping = static_cast<Mapping>(entry["mapping"].get<int>());

            if (entry.contains("repeat")) texture->repeat = vector2From(entry["repeat"], {1, 1});
            if (entry.contains("offset")) texture->offset = vector2From(entry["offset"]);
            if (entry.contains("center")) texture->center = vector2From(entry["center"]);
            texture->rotation = value(entry, "rotation", 0.f);
            texture->channel = value(entry, "channel", 0);
            if (entry.contains("threeppMatrix") && entry["threeppMatrix"].size() == 9) {
                for (size_t i = 0; i < 9; ++i) texture->matrix.elements[i] = numberFrom(entry["threeppMatrix"][i]);
                texture->matrixAutoUpdate = false;
            }

            if (entry.contains("wrap") && entry["wrap"].is_array() && entry["wrap"].size() >= 2) {
                texture->wrapS = static_cast<TextureWrapping>(entry["wrap"][0].get<int>());
                texture->wrapT = static_cast<TextureWrapping>(entry["wrap"][1].get<int>());
            }

            if (entry.contains("format")) texture->format = formatFromJson(entry["format"].get<int>());
            if (const auto name = value<std::string>(entry, "internalFormat", ""); !name.empty()) texture->internalFormat = name;
            if (entry.contains("type")) texture->type = static_cast<Type>(entry["type"].get<int>());
            // The pixels decide between 8 bits and float: a document can tag a
            // float texture whose image it holds only as an 8-bit PNG, and an
            // upload of those bytes as floats reads past them. Floats under a
            // HalfFloat tag go back to half floats (an EXR decodes to float).
            if (!texture->images().empty()) {
                const auto& first = texture->images().front();
                if (first.isFloat() && texture->type == Type::HalfFloat) {
                    for (auto& image : texture->images()) {
                        if (!image.isFloat()) continue;
                        const auto& floats = image.data<float>();
                        std::vector<std::uint16_t> halves(floats.size());
                        for (std::size_t i = 0; i < floats.size(); ++i) halves[i] = DataUtils::toHalfFloat(floats[i]);
                        image.setData(std::move(halves));
                    }
                } else if (first.isFloat()) {
                    texture->type = Type::Float;
                } else if (first.isHalfFloat()) {
                    texture->type = Type::HalfFloat;
                } else if (texture->type == Type::Float || texture->type == Type::HalfFloat) {
                    texture->type = Type::UnsignedByte;
                }
            }

            if (entry.contains("threeppColorSpace")) {
                texture->colorSpace = static_cast<ColorSpace>(entry["threeppColorSpace"].get<int>());
            } else if (entry.contains("encoding")) {
                texture->colorSpace = colorSpaceFromJsonEncoding(entry["encoding"].get<int>());
            } else if (entry.contains("colorSpace") && entry["colorSpace"].is_string()) {
                texture->colorSpace = colorSpaceFromName(entry["colorSpace"].get<std::string>());
            }

            if (entry.contains("minFilter")) texture->minFilter = static_cast<Filter>(entry["minFilter"].get<int>());
            if (entry.contains("magFilter")) texture->magFilter = static_cast<Filter>(entry["magFilter"].get<int>());
            texture->anisotropy = value(entry, "anisotropy", 1);

            texture->unpackAlignment = value(entry, "unpackAlignment", 4);
            texture->generateMipmaps = value(entry, "generateMipmaps", true);
            // Beside "threeppFlipY" three.js's `flipY` is always false; see writeTexture.
            texture->flipY = value(entry, "threeppFlipY", writtenByThreeJs(entry) ? value(entry, "flipY", true) : true);

            texture->needsUpdate();

            textures[texture->uuid()] = texture;
        }

        return textures;
    }

    MaterialMap parseMaterials(const json& j, const TextureMap& textures, Warnings& warnings) {

        MaterialMap materials;
        if (!j.is_array()) return materials;

        for (const auto& entry : j) {
            if (!entry.contains("uuid")) continue;

            const auto type = value<std::string>(entry, "type", "MeshStandardMaterial");

            auto material = createMaterial(type);
            if (!material) {
                // Mirrors three.js MaterialLoader, which falls back to the
                // default material rather than failing the whole document.
                warnings.add("unsupported material type '" + type + "' - falling back to MeshStandardMaterial");
                material = MeshStandardMaterial::create();
            }

            material->setUuid(entry["uuid"].get<std::string>());
            material->name = value<std::string>(entry, "name", "");

            material->setValues(collectMaterialValues(*material, entry, textures, warnings));
            applyThreeppMaterialExtensions(*material, entry, textures, warnings);

            if (auto* withDefines = utils::typeCast<MaterialWithDefines>(material.get())) {
                if (entry.contains("defines") && entry["defines"].is_object()) {
                    for (auto it = entry["defines"].begin(); it != entry["defines"].end(); ++it) {
                        if (it.value().is_string()) withDefines->defines[it.key()] = it.value().get<std::string>();
                    }
                }
            }

            materials[material->uuid()] = material;
        }

        return materials;
    }

    GeometryMap parseGeometries(const json& j, BufferCache& buffers, Warnings& warnings) {

        GeometryMap geometries;
        if (!j.is_array()) return geometries;

        for (const auto& entry : j) {
            if (!entry.contains("uuid")) continue;

            const auto type = value<std::string>(entry, "type", "BufferGeometry");

            std::shared_ptr<BufferGeometry> geometry;

            if (type == "LatheGeometry" && (!entry.contains("points") || entry["points"].empty())) {
                warnings.add("LatheGeometry '" + entry["uuid"].get<std::string>() + "' has no points - skipped");
                continue;
            }

            if (type == "BufferGeometry" || type == "InstancedBufferGeometry") {
                if (entry.contains("data")) {
                    geometry = parseDataGeometry(entry["data"], buffers, warnings);
                } else {
                    geometry = BufferGeometry::create();
                }
            } else {
                try {
                    geometry = parametricGeometry(type, entry);
                } catch (const std::exception& e) {
                    warnings.add("geometry '" + entry["uuid"].get<std::string>() + "' could not be built: " + e.what());
                    continue;
                }
                if (!geometry && entry.contains("data")) {
                    geometry = parseDataGeometry(entry["data"], buffers, warnings);
                }
                if (!geometry) {
                    warnings.add("unsupported geometry type '" + type + "'");
                    continue;
                }
            }

            geometry->uuid = entry["uuid"].get<std::string>();
            geometry->name = value<std::string>(entry, "name", "");
            if (entry.contains("threeppDrawRange") && entry["threeppDrawRange"].size() >= 2) {
                geometry->setDrawRange(entry["threeppDrawRange"][0].get<int>(), entry["threeppDrawRange"][1].get<int>());
            }

            geometries[geometry->uuid] = geometry;
        }

        return geometries;
    }

    AnimationMap parseAnimations(const json& j, Warnings& warnings) {

        AnimationMap animations;
        if (!j.is_array()) return animations;

        for (const auto& entry : j) {

            std::vector<std::shared_ptr<KeyframeTrack>> tracks;
            if (entry.contains("tracks")) {
                for (const auto& t : entry["tracks"]) {
                    if (auto track = parseTrack(t, warnings)) tracks.push_back(track);
                }
            }

            auto clip = std::make_shared<AnimationClip>(
                    value<std::string>(entry, "name", ""),
                    value(entry, "duration", 1.f),
                    tracks,
                    blendModeFromJson(value(entry, "blendMode", 2500)));

            if (entry.contains("uuid")) clip->setUuid(entry["uuid"].get<std::string>());

            animations[clip->uuid()] = clip;
        }

        return animations;
    }

}// namespace threepp::objectjson
