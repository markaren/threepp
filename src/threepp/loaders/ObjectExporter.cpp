// https://github.com/mrdoob/three.js/blob/r129/src/core/Object3D.js (toJSON)
// https://github.com/mrdoob/three.js/blob/r129/src/materials/Material.js (toJSON)
// https://github.com/mrdoob/three.js/blob/r129/src/core/BufferGeometry.js (toJSON)
// https://github.com/mrdoob/three.js/blob/r129/src/textures/Texture.js (toJSON)

#include "threepp/loaders/ObjectExporter.hpp"

#include "threepp/animation/AnimationClip.hpp"
#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/extras/DataUtils.hpp"
#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/extras/vegetation/ScatterField.hpp"
#include "threepp/extras/vegetation/TreeLod.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/geometries.hpp"
#include "threepp/geometries/LatheGeometry.hpp"
#include "threepp/geometries/OctahedronGeometry.hpp"
#include "threepp/geometries/PolyhedronGeometry.hpp"
#include "threepp/geometries/TorusKnotGeometry.hpp"
#include "threepp/lights/SpotLightShadow.hpp"
#include "threepp/lights/lights.hpp"
#include "threepp/materials/materials.hpp"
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
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Robot.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/CubeTexture.hpp"
#include "threepp/textures/DataTexture3D.hpp"

#include "ObjectJsonConstants.hpp"
#include "ObjectJsonParse.hpp"
#include "threepp/utils/FileBytes.hpp"
#include "threepp/loaders/AssetSource.hpp"
#include "threepp/loaders/SplatLoader.hpp"
#include "threepp/objects/SplatCloud.hpp"
#include "threepp/utils/Base64.hpp"
#include "threepp/utils/TypeCast.hpp"
#include "threepp/utils/ZipReader.hpp"
#include "threepp/utils/ZipWriter.hpp"

#include <nlohmann/json.hpp>

#include "stb_image_write.h"

#include <cstdint>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include "threepp/utils/Log.hpp"
#include <map>
#include <memory>
#include <any>
#include <optional>
#include <sstream>
#include <set>
#include <string_view>
#include <unordered_set>
#include <utility>

// ordered_json keeps object keys in insertion order, so the same scene always
// dumps to a byte-identical document (autosave/VCS diffs stay minimal).
using json = nlohmann::ordered_json;
namespace {
    constinit threepp::log::Category kLog{"loader.object"};
}

using namespace threepp;
using namespace threepp::objectjson;

namespace {

    // One kind of shared resource, as far as it has been written.
    template<class T>
    struct Written {

        std::unordered_map<const T*, std::string> ids;
        std::unordered_map<std::string, T*> owners;
    };

    // Collector for the shared, uuid-keyed top-level arrays. Insertion order is
    // scene-traversal order, which makes exports reproducible run to run.
    struct Meta {

        ImageStorage imageStorage{ImageStorage::Embed};
        ModelStorage modelStorage{ModelStorage::Embed};
        std::filesystem::path resourcePath;

        // Non-null while writing a .tpz. Images and geometry become members of
        // it and the JSON keeps a url where the bytes would have been.
        ZipWriter* archive{nullptr};

        std::vector<json> geometries;
        std::vector<json> materials;
        std::vector<json> textures;
        std::vector<json> images;
        std::vector<json> skeletons;
        std::vector<json> animations;

        std::vector<std::string> warnings;

        Written<BufferGeometry> geometryIds;
        Written<Material> materialIds;
        Written<Texture> textureIds;
        Written<Skeleton> skeletonIds;
        Written<const AnimationClip> clipIds;

        // Nodes written under another uuid than their own; see nameNodes.
        std::unordered_map<const Object3D*, std::string> nodeIds;

        // The last geometry of each type built from its parameters alone; see
        // asBuilt.
        struct Built {
            json parameters;
            std::shared_ptr<BufferGeometry> geometry;
        };
        std::unordered_map<std::string, Built> built;

        // The linked assets that travel inside this archive: source (a path, or
        // a "<archive>|<entry>" mark) -> entry name. Filled in one pass before
        // the walk, because the numbering is over the whole scene's sources and
        // because a file pointed at by three subtrees still goes in once. Empty
        // unless writing an archive under ModelStorage::Reference.
        std::map<std::string, std::string> assetEntries;

        // Path as it should appear in the document: relative to resourcePath
        // when that is possible, so a scene and its assets can be moved or
        // checked in together. Absolute otherwise — a wrong relative path is
        // worse than an honest absolute one.
        [[nodiscard]] std::string reference(const std::filesystem::path& path) const {

            if (resourcePath.empty()) return utils::pathToUtf8(path);

            std::error_code ec;
            const auto relative = std::filesystem::relative(path, resourcePath, ec);
            if (ec || relative.empty()) return utils::pathToUtf8(path);

            return utils::pathToUtf8(relative);
        }

        // The uuid a resource is written under, and whether it is yet to be
        // written. Two different ones can share a uuid (a file loaded twice
        // into a scene keeps its uuids): `same` says whether the resource is
        // what is already written under it, and if not it gets one of its own.
        template<class T, class Same>
        std::pair<std::string, bool> claim(Written<T>& written, T& resource, const std::string& uuid,
                                           const char* kind, const Same& same) {

            if (const auto it = written.ids.find(&resource); it != written.ids.end()) return {it->second, false};

            std::string id = uuid;
            for (int n = 2;; ++n) {

                const auto [owner, first] = written.owners.emplace(id, &resource);
                if (first || same(*owner->second)) {

                    if (first && id != uuid) {
                        warn("two different " + std::string(kind) + " objects share the uuid '" + uuid +
                             "' - the second is written as '" + id + "'");
                    }
                    written.ids.emplace(&resource, id);
                    return {id, first};
                }
                id = uuid + "-" + std::to_string(n);
            }
        }

        [[nodiscard]] const std::string& nodeId(const Object3D& node) const {

            const auto it = nodeIds.find(&node);
            return it == nodeIds.end() ? node.uuid : it->second;
        }

        void warn(std::string message) {

            THREEPP_LOG(kLog, Warn) << message;
            warnings.push_back(std::move(message));
        }
    };

    // Object types this format cannot carry, dropped with a warning rather than
    // written out to be thrown away on load.
    //
    // SplatCloud is NOT one of them any more: writeSplatCloud below writes a
    // reference to the file the splats came from (see splatSourceKey), which is
    // the only sane container for a scan. It used to be, and the reason is
    // worth keeping: as a Mesh it would otherwise take the mesh branch and
    // write its unit quad and a RawShaderMaterial whose DataTextures are not
    // serialized, and as an InstancedMesh before that it wrote 16 identity
    // floats per splat.
    //
    // ParticleField: the failure is quieter and worse. It IS a Mesh, so the
    // mesh branch below writes it happily — and what it writes is the zero-area
    // placeholder triangle the type carries on purpose (see ParticleField.hpp),
    // because the particles live in device memory and the capacity, emitter and
    // representations are not serializable state. ObjectLoader has no case for
    // it either, so the node vanishes on load having cost bytes. Authored
    // particles are a Group carrying ParticleFieldConfig; the field itself is
    // runtime content that overlays and play sessions own, and one reaching the
    // document at all is a bug this net catches rather than permits.
    //
    // Matched on type() rather than by dynamic_cast, for symmetry with
    // ObjectLoader's dispatch (a type() string table) and so the exporter does
    // not have to include the splat or particle headers to know what it cannot
    // write.
    bool isUnexportable(const Object3D& object) {

        return object.type() == "ParticleField";
    }

    std::string unexportableReason(const Object3D& object) {

        return "skipping " + object.type() + " '" +
               (object.name.empty() ? object.uuid : object.name) +
               "': particle fields are runtime content built from userData[\"particles\"], "
               "not document nodes, it will not be in the saved document";
    }

    // ------------------------------------------------------------ splat clouds

    // A userData string, or empty when the key is absent or not a string.
    std::string userDataString(const Object3D& object, const char* key) {

        const auto it = object.userData.find(key);
        if (it == object.userData.end()) return {};
        if (const auto* s = std::any_cast<std::string>(&it->second)) return *s;
        return {};
    }

    // The importer's ops string ("cull=1;removed=812;flipX=1;lod=-1;points=0",
    // SplatImportConfig in editor-core) read for the three entries a reload
    // has to replay. flipX is not one of them: the importer put the half-turn
    // on the node's rotation, and the matrix carries it.
    void parseSplatOps(const std::string& ops, bool& cull, int& lod, bool& pointCloud) {

        cull = false;
        lod = -1;
        pointCloud = false;

        std::size_t start = 0;
        while (start < ops.size()) {
            const auto end = ops.find(';', start);
            const auto pair = ops.substr(start, end == std::string::npos ? std::string::npos : end - start);
            const auto eq = pair.find('=');
            if (eq != std::string::npos) {
                const auto key = pair.substr(0, eq);
                const auto value = pair.substr(eq + 1);
                if (key == "cull") cull = value == "1" || value == "true";
                else if (key == "lod") lod = std::atoi(value.c_str());
                else if (key == "points") pointCloud = value == "1" || value == "true";
            }
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }

    // The splats of a cloud as a .ply, for an archive or a sidecar. Of a cloud
    // with several detail levels, the finest: they are alternatives, which a
    // .ply has no way to say.
    void writeSplatPly(const SplatCloud& cloud, std::ostream& out) {

        const auto& data = cloud.data();
        if (cloud.lodTable().empty()) {

            SplatLoader::writePly(data, out);
            return;
        }

        const auto& level = cloud.lodTable().levels.front();
        const auto part = [&](const auto& values, std::size_t perSplat) {
            const auto begin = values.begin() + static_cast<std::ptrdiff_t>(level.base * perSplat);
            return std::decay_t<decltype(values)>(begin, begin + static_cast<std::ptrdiff_t>(level.count * perSplat));
        };
        SplatData finest;
        finest.shDegree = data.shDegree;
        finest.means = part(data.means, 1);
        finest.scales = part(data.scales, 1);
        finest.rotations = part(data.rotations, 1);
        finest.opacities = part(data.opacities, 1);
        finest.sh = part(data.sh, static_cast<std::size_t>(data.coeffCount()) * 3);
        SplatLoader::writePly(finest, out);
    }

    // Writes the `threeppSplat` block: WHERE the splats come from and what to do
    // to them on the way in, never the splats. Four cases, by what the exporter
    // has to work with:
    //
    //   archive          the cloud's source file is copied in as a member
    //                    (any container: .ply, .sog, .zip) and the ops replay
    //                    on it; a cloud with no file, or a SOG folder (not a
    //                    file), is written as a .ply member with no ops
    //   source file      a path, relative to the document when possible — the
    //                    same rule as a linked model, and ModelStorage does not
    //                    change it: embedding gigabytes into JSON is not a mode
    //   no file, a dir   a sidecar splats/<uuid>.ply next to the document
    //   neither          a pathless block; a load has nothing to read and
    //                    says so
    //
    // The point-mode look rides along; the sort, LOD and everything else are
    // derived from the data again on load.
    void writeSplatCloud(Object3D& object, json& data, Meta& meta) {

        auto* cloud = dynamic_cast<SplatCloud*>(&object);
        if (!cloud) return;

        const std::string source = userDataString(object, splatSourceKey);
        bool cull = false, pointCloud = false;
        int lod = -1;
        parseSplatOps(userDataString(object, splatOpsKey), cull, lod, pointCloud);

        std::error_code ec;
        const bool sourceIsFile = !source.empty() &&
                                  std::filesystem::is_regular_file(utils::pathFromUtf8(source), ec);
        const bool sourceIsDir = !source.empty() &&
                                 std::filesystem::is_directory(utils::pathFromUtf8(source), ec);

        std::string path;
        bool embedded = false;// the bytes are a fresh .ply of the data: no ops apply

        if (meta.archive) {

            if (sourceIsFile) {
                if (auto bytes = utils::readFileBytes(utils::pathFromUtf8(source))) {
                    const auto ext = utils::pathToUtf8(utils::pathFromUtf8(source).extension());
                    path = std::string(archiveSplatDir) + meta.nodeId(object) + (ext.empty() ? ".ply" : ext);
                    meta.archive->add(path, std::move(*bytes));
                }
            }
            if (path.empty()) {
                if (sourceIsDir) {
                    meta.warn("'" + (object.name.empty() ? object.uuid : object.name) +
                              "' came from a SOG folder, which cannot travel inside an archive - "
                              "its splats are written as a .ply member instead");
                }
                path = std::string(archiveSplatDir) + meta.nodeId(object) + ".ply";
                std::ostringstream out(std::ios::binary);
                writeSplatPly(*cloud, out);
                const auto ply = out.view();
                meta.archive->add(path, std::vector<unsigned char>(ply.begin(), ply.end()));
                embedded = true;
            }

        } else if (!source.empty()) {

            path = meta.reference(utils::pathFromUtf8(source));

        } else if (!meta.resourcePath.empty()) {

            const auto dir = meta.resourcePath / splatSidecarDir;
            std::filesystem::create_directories(dir, ec);
            const auto file = dir / (meta.nodeId(object) + ".ply");
            std::ofstream out(file, std::ios::binary);
            writeSplatPly(*cloud, out);
            if (out) {
                path = std::string(splatSidecarDir) + meta.nodeId(object) + ".ply";
                embedded = true;
            } else {
                meta.warn("'" + (object.name.empty() ? object.uuid : object.name) +
                          "' has no source file and its sidecar could not be written: '" + utils::pathToUtf8(file) + "'");
            }
        }
        // else: pathless, see above.

        json ref;
        ref["path"] = path;
        ref["cull"] = embedded ? false : cull;
        ref["lod"] = embedded ? -1 : lod;
        ref["pointCloud"] = embedded ? false : pointCloud;
        ref["count"] = cloud->splatCount();
        ref["pointMix"] = cloud->pointMix();
        ref["pointSize"] = cloud->pointSize();
        data["threeppSplat"] = ref;
    }

    // Deterministic iteration over threepp's unordered maps.
    template<class Map>
    std::vector<std::string> sortedKeys(const Map& map) {

        std::vector<std::string> keys;
        keys.reserve(map.size());
        for (const auto& [key, _] : map) keys.push_back(key);
        std::sort(keys.begin(), keys.end());

        return keys;
    }

    // -0.f and 0.f compare equal but serialize differently ("-0.0" vs "0.0").
    // Matrix4::compose() produces negative zeros for ordinary transforms, so an
    // exported document that is loaded and re-exported would otherwise differ
    // from the original on those bytes alone - which defeats the point of
    // deterministic output for autosave diffs.
    constexpr float noNegativeZero(float v) {

        return v == 0.f ? 0.f : v;
    }

    json toArray(const Matrix4& m) {

        json out = json::array();
        for (const auto e : m.elements) out.push_back(noNegativeZero(e));
        return out;
    }

    json toArray(const Vector2& v) {

        return json::array({noNegativeZero(v.x), noNegativeZero(v.y)});
    }

    json toArray(const Vector3& v) {

        return json::array({noNegativeZero(v.x), noNegativeZero(v.y), noNegativeZero(v.z)});
    }

    // x, y, z, w: the order of three.js' Quaternion.fromArray
    json toArray(const Quaternion& q) {

        return json::array({noNegativeZero(q.x), noNegativeZero(q.y), noNegativeZero(q.z), noNegativeZero(q.w)});
    }

    // A node's placement: "position", "quaternion" and "scale", the keys
    // three.js' ObjectLoader reads for a node that has no "matrix". They are
    // the node's own floats, so a load followed by a save writes the same
    // text. A matrix does not: composed from the three and decomposed again on
    // load it gives other floats (a scale of 0.99999994 after a quarter turn),
    // and a document written as matrices changed on every save after a load
    // (2026-11-20: 33 of the 88 nodes of the Hover Arena example on the first
    // re-save, 22 on the second, 19 on the third).
    //
    // A node whose matrix is authoritative (matrixAutoUpdate off) is written
    // as that matrix, which three.js' ObjectLoader also reads.
    // Returns whether the matrix form was written.
    bool writeTransform(json& out, const Object3D& object) {

        if (const auto order = object.rotation.getOrder(); order != Euler::default_order) {
            out["threeppRotationOrder"] = rotationOrderNames[static_cast<int>(order)];
        }

        if (!object.matrixAutoUpdate) {
            out["matrix"] = toArray(*object.matrix);
            return true;
        }

        out["position"] = toArray(object.position);
        out["quaternion"] = toArray(object.quaternion);
        out["scale"] = toArray(object.scale);
        return false;
    }

    // `up` (three.js's key) and the node state three.js has none for, each only
    // when it was set.
    void writeNodeState(json& out, const Object3D& object) {

        if (!object.up.equals(Vector3(0, 1, 0))) out["up"] = toArray(object.up);
        if (object.resident) out["threeppResident"] = true;
        if (object.rayShadowDistance() != 0) out["threeppRayShadowDistance"] = object.rayShadowDistance();
        if (object.rayShadowFrom() != 0) out["threeppRayShadowFrom"] = object.rayShadowFrom();
        if (object.rayShadowStandIn()) out["threeppRayShadowStandIn"] = true;
        if (object.rayCastShadow()) out["threeppRayCastShadow"] = *object.rayCastShadow();
    }

    // The hex three.js reads, which holds a component up to 1. A brighter colour
    // is written as the hex of its hue and the factor it is multiplied by.
    void writeColor(json& out, const char* key, const Color& c) {

        const float peak = std::max({c.r, c.g, c.b});
        // within what the hex rounds away
        if (!(peak > 1.f + 0.5f / 255.f)) {
            out[key] = c.getHex();
            return;
        }
        Color hue(c);
        out[key] = hue.multiplyScalar(1.f / peak).getHex();
        out["threeppColorScale"][key] = peak;
    }

    json writeUserData(const std::unordered_map<std::string, std::any>& userData, Meta& meta) {

        json out = json::object();

        for (const auto& key : sortedKeys(userData)) {

            const auto& value = userData.at(key);

            if (value.type() == typeid(bool)) {
                out[key] = std::any_cast<bool>(value);
            } else if (value.type() == typeid(int)) {
                out[key] = std::any_cast<int>(value);
            } else if (value.type() == typeid(unsigned int)) {
                out[key] = std::any_cast<unsigned int>(value);
            } else if (value.type() == typeid(std::int64_t)) {
                out[key] = std::any_cast<std::int64_t>(value);
            } else if (value.type() == typeid(float)) {
                out[key] = std::any_cast<float>(value);
            } else if (value.type() == typeid(double)) {
                out[key] = std::any_cast<double>(value);
            } else if (value.type() == typeid(std::string)) {
                out[key] = std::any_cast<std::string>(value);
            } else if (value.type() == typeid(const char*)) {
                out[key] = std::string(std::any_cast<const char*>(value));
            } else {
                meta.warn("skipping userData entry '" + key + "': unsupported type " + value.type().name());
            }
        }

        return out;
    }

    // ------------------------------------------------------------- images

    void pngWriter(void* context, void* data, int size) {

        auto* out = static_cast<std::vector<unsigned char>*>(context);
        const auto* bytes = static_cast<unsigned char*>(data);
        out->insert(out->end(), bytes, bytes + size);
    }

    std::optional<std::vector<unsigned char>> encodePng(const Image& image) {

        // Compressed blocks are not pixels; as a PNG they come back as noise.
        if (image.compressedFormat) return std::nullopt;

        const int channels = image.channels();
        if (channels < 1 || channels > 4) return std::nullopt;
        if (image.width() == 0 || image.height() == 0) return std::nullopt;
        // The slices of a 3D texture go in one below the other.
        const int rows = static_cast<int>(image.height() * std::max(image.depth(), 1u));

        std::vector<unsigned char> pixels;
        if (image.isFloat()) {
            const auto& src = image.data<float>();
            pixels.resize(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                pixels[i] = static_cast<unsigned char>(std::lround(std::clamp(src[i], 0.f, 1.f) * 255.f));
            }
        } else if (image.isHalfFloat()) {
            const auto& src = image.data<std::uint16_t>();
            pixels.resize(src.size());
            for (size_t i = 0; i < src.size(); ++i) {
                const float v = DataUtils::fromHalfFloat(src[i]);
                pixels[i] = static_cast<unsigned char>(std::lround(std::clamp(v, 0.f, 1.f) * 255.f));
            }
        } else {
            pixels = image.data<unsigned char>();
        }

        std::vector<unsigned char> png;
        const int stride = static_cast<int>(image.width()) * channels;
        if (!stbi_write_png_to_func(pngWriter, &png,
                                    static_cast<int>(image.width()),
                                    rows,
                                    channels, pixels.data(), stride)) {
            return std::nullopt;
        }

        return png;
    }

    std::optional<std::string> encodePngDataUrl(const Image& image) {

        auto png = encodePng(image);
        if (!png) return std::nullopt;

        return "data:image/png;base64," + utils::base64Encode(*png);
    }

    // A float or half-float image as an uncompressed scanline OpenEXR, which
    // holds it exactly where a PNG clamps it to 8 bits, and which EXRLoader
    // reads back: R, G, B and A as far as the image has them, its rows in the
    // order it holds them (the entry says flipY: false beside it).
    std::optional<std::vector<unsigned char>> encodeExr(const Image& image) {

        const bool half = image.isHalfFloat();
        if (!half && !image.isFloat()) return std::nullopt;

        const int channels = image.channels();
        if (channels < 1 || channels > 4 || image.depth() > 0) return std::nullopt;
        if (image.width() == 0 || image.height() == 0) return std::nullopt;
        const auto width = static_cast<std::int32_t>(image.width());
        const auto height = static_cast<std::int32_t>(image.height());

        std::vector<unsigned char> out;
        const auto put = [&out](const void* data, std::size_t size) {
            const auto* bytes = static_cast<const unsigned char*>(data);
            out.insert(out.end(), bytes, bytes + size);
        };
        const auto putI32 = [&put](std::int32_t v) { put(&v, 4); };
        const auto putString = [&put](std::string_view text) {
            put(text.data(), text.size());
            put("", 1);
        };
        const auto attribute = [&](std::string_view name, std::string_view type, std::int32_t size) {
            putString(name);
            putString(type);
            putI32(size);
        };

        // The channels in the alphabetical order EXR keeps them in, each with
        // the component of a pixel it holds.
        std::vector<std::pair<std::string_view, int>> stored;
        for (const auto& channel : {std::pair<std::string_view, int>{"A", 3}, {"B", 2}, {"G", 1}, {"R", 0}}) {
            if (channel.second < channels) stored.push_back(channel);
        }
        const std::size_t sampleSize = half ? 2 : 4;

        putI32(20000630);// magic
        putI32(2);       // version 2: one part, scanlines

        attribute("channels", "chlist", static_cast<std::int32_t>(stored.size() * 18 + 1));
        for (const auto& [name, component] : stored) {
            putString(name);
            putI32(half ? 1 : 2);// HALF or FLOAT
            putI32(0);           // pLinear and three reserved bytes
            putI32(1);           // x sampling
            putI32(1);           // y sampling
        }
        put("", 1);

        const std::int32_t window[4]{0, 0, width - 1, height - 1};
        const float one = 1.f;
        const float center[2]{0.f, 0.f};
        attribute("compression", "compression", 1);
        put("", 1);// NONE
        attribute("dataWindow", "box2i", 16);
        put(window, sizeof(window));
        attribute("displayWindow", "box2i", 16);
        put(window, sizeof(window));
        attribute("lineOrder", "lineOrder", 1);
        put("", 1);// INCREASING_Y
        attribute("pixelAspectRatio", "float", 4);
        put(&one, 4);
        attribute("screenWindowCenter", "v2f", 8);
        put(center, sizeof(center));
        attribute("screenWindowWidth", "float", 4);
        put(&one, 4);
        put("", 1);// end of the header

        // One scanline per chunk; the offset table says where each one starts.
        const std::size_t lineBytes = static_cast<std::size_t>(width) * stored.size() * sampleSize;
        std::uint64_t offset = out.size() + static_cast<std::size_t>(height) * 8;
        for (std::int32_t y = 0; y < height; ++y) {
            put(&offset, 8);
            offset += 8 + lineBytes;
        }

        for (std::int32_t y = 0; y < height; ++y) {
            putI32(y);
            putI32(static_cast<std::int32_t>(lineBytes));
            for (const auto& [name, component] : stored) {
                for (std::int32_t x = 0; x < width; ++x) {
                    const auto i = (static_cast<std::size_t>(y) * width + x) * channels + component;
                    if (half) {
                        put(&image.data<std::uint16_t>()[i], 2);
                    } else {
                        put(&image.data<float>()[i], 4);
                    }
                }
            }
        }

        return out;
    }

    std::optional<std::string> encodeImageDataUrl(const Image& image) {

        if (!image.isFloat() && !image.isHalfFloat()) return encodePngDataUrl(image);

        auto exr = encodeExr(image);
        if (!exr) return std::nullopt;

        return "data:image/x-exr;base64," + utils::base64Encode(*exr);
    }

    // ------------------------------------------------------------ textures

    std::string writeTexture(Texture& texture, Meta& meta);

    // A texture can be written as a path only when its pixels came from one
    // file. A cube map is six faces behind a single `sourceFile`, so there is
    // nothing to point the other five at; it embeds like it always did.
    bool canReference(const Texture& texture) {

        return !texture.sourceFile.empty() && texture.images().size() != 6;
    }

    // A float image as a PNG comes back clamped to 8 bits, and compressed
    // blocks not at all, so these are stored as the bytes they came from when
    // the texture still has them (floats without them go in as an EXR).
    bool lossyAsPng(const Image& image) {

        return image.isFloat() || image.isHalfFloat() || image.compressedFormat.has_value();
    }

    struct OriginalBytes {
        std::vector<unsigned char> bytes;
        std::string extension;
        bool flipY;
    };

    // The bytes a single image was decoded from, with the row order it was
    // decoded in: its source file, else the encoded image the texture keeps.
    std::optional<OriginalBytes> originalBytes(const Texture& texture) {

        if (canReference(texture)) {
            if (auto bytes = utils::readFileBytes(texture.sourceFile)) {
                return OriginalBytes{std::move(*bytes), utils::pathToUtf8(texture.sourceFile.extension()), texture.flipY};
            }
        }
        if (const auto& encoded = texture.encodedSource; !encoded.empty() && texture.images().size() != 6) {
            return OriginalBytes{*encoded.bytes, encoded.extension, encoded.flipY};
        }
        return std::nullopt;
    }

    bool sameImage(const Image& a, const Image& b) {

        if (a.width() != b.width() || a.height() != b.height() || a.depth() != b.depth() ||
            a.compressedFormat != b.compressedFormat ||
            a.isFloat() != b.isFloat() || a.isHalfFloat() != b.isHalfFloat()) return false;
        if (a.isFloat()) return a.data<float>() == b.data<float>();
        if (a.isHalfFloat()) return a.data<std::uint16_t>() == b.data<std::uint16_t>();
        return a.data<unsigned char>() == b.data<unsigned char>();
    }

    // Whether the bytes a texture came from still hold its pixels. Only one
    // that asked for another upload after its loader did (needsUpdate) is
    // decoded again to see: most such changed a filter or the wrapping.
    bool pixelsAsLoaded(const Texture& texture) {

        if (texture.version() <= 1 || texture.images().empty()) return true;

        const auto original = originalBytes(texture);
        if (!original) return true;

        const auto& image = texture.images().front();
        const auto decoded = decodeImageBytes(original->bytes, image.channels(), original->flipY);
        if (decoded.images.empty()) return true;

        const auto& first = decoded.images.front();
        // Floats kept as halves cannot be told apart from edited ones here.
        if (first.isFloat() != image.isFloat() || first.isHalfFloat() != image.isHalfFloat()) return true;
        return sameImage(first, image);
    }

    std::string mimeType(std::string extension) {

        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (extension == ".png") return "image/png";
        if (extension == ".jpg" || extension == ".jpeg") return "image/jpeg";
        if (extension == ".hdr") return "image/vnd.radiance";
        if (extension == ".exr") return "image/x-exr";
        if (extension == ".dds") return "image/vnd-ms.dds";
        return "application/octet-stream";
    }

    // Writes the texture's pixels into the archive and fills in the entry's
    // `url`. Three ways in, and they do not want the same row order on the way
    // back out (see ObjectLoader::decodeImage, which this is the other half of):
    //
    //   original bytes  the file the texture was loaded from, copied whole.
    //                   Re-reading it is an import like any other, so the loader
    //                   decodes it with flipY defaulted to true, exactly as
    //                   ImageStorage::Reference does with the same bytes on disk;
    //                   a texture decoded the other way says so on its entry.
    //   retained bytes  a texture that came out of a .glb has no file, but it
    //                   does still have the encoded bytes it was decoded from.
    //                   Just as original, and just as free — but the importer
    //                   picked the row order (glTF decodes top-down), so the
    //                   entry states it when it is not the default.
    //   PNG fallback    a procedural texture, or a cube map, has neither, and
    //                   one whose pixels were changed since has no use for them
    //                   (`asLoaded` false, see pixelsAsLoaded). The
    //                   rows are written in the order the texture holds them, so
    //                   the entry says flipY: false — the same contract the
    //                   base64 form has always had.
    bool writeArchiveImage(const Texture& texture, const std::vector<Image>& images,
                           const std::string& imageUuid, bool asLoaded, json& entry, Meta& meta) {

        const std::string base = std::string(archiveImageDir) + imageUuid;

        if (asLoaded && canReference(texture)) {

            // The texture's source file, verbatim. An archive stores these
            // bytes rather than re-encoding the pixels: they are already
            // compressed, in a format chosen for the image, and a PNG
            // round-trip through stb would be both slower and (for a
            // photographic JPEG) larger.
            if (auto bytes = utils::readFileBytes(texture.sourceFile)) {

                const auto name = base + utils::pathToUtf8(texture.sourceFile.extension());
                meta.archive->add(name, std::move(*bytes));
                entry["url"] = name;
                if (!texture.flipY) entry["flipY"] = false;
                return true;
            }

            meta.warn("texture '" + (texture.name.empty() ? texture.uuid() : texture.name) +
                      "': cannot read '" + utils::pathToUtf8(texture.sourceFile) +
                      "' - the archive gets a re-encoded PNG of the pixels in memory instead");
        }

        // One blob is one image, so this is no use to a cube map's six faces.
        if (const auto& encoded = texture.encodedSource; asLoaded && !encoded.empty() && images.size() != 6) {

            const auto name = base + encoded.extension;
            meta.archive->add(name, std::vector<unsigned char>{encoded.bytes->begin(), encoded.bytes->end()});
            entry["url"] = name;
            // A member decodes with flipY true unless its entry says otherwise,
            // and a source file's member says nothing: written only when false,
            // bytes kept from a loaded member save back to the entry they came from.
            if (!encoded.flipY) entry["flipY"] = false;
            return true;
        }

        json urls = json::array();
        for (std::size_t i = 0; i < images.size(); ++i) {

            // Floats go in as an EXR, which holds them exactly.
            const bool exr = images[i].isFloat() || images[i].isHalfFloat();
            auto bytes = exr ? encodeExr(images[i]) : encodePng(images[i]);
            if (!bytes) return false;
            const std::string extension = exr ? ".exr" : ".png";

            // A cube map is six faces behind one texture, so the face index is
            // part of the name; a plain texture keeps the bare uuid.
            const auto name = images.size() == 6
                                      ? base + "-" + std::to_string(i) + extension
                                      : base + extension;
            meta.archive->add(name, std::move(*bytes));
            urls.push_back(name);
        }

        entry["url"] = images.size() == 6 ? urls : urls.front();
        entry["flipY"] = false;

        return true;
    }

    // Emits the `images` entry backing `texture`, written under `textureUuid`,
    // and returns its uuid, or an empty string when there is no CPU-side pixel
    // data to embed.
    std::string writeImage(const Texture& texture, const std::string& textureUuid, bool asLoaded, Meta& meta) {

        const auto& images = texture.images();
        if (images.empty()) return {};

        // Deterministic and stable across a single export: the image entry is
        // keyed off the owning texture, which is what three.js effectively does
        // too (it stamps a uuid onto the HTMLImage the first time it sees it).
        const std::string imageUuid = textureUuid + "-image";

        json entry;
        entry["uuid"] = imageUuid;
        if (const auto depth = images.front().depth(); depth > 0) entry["threeppDepth"] = depth;

        const bool isCube = images.size() == 6;

        // Inside an archive every texture is stored the same way, whatever the
        // caller asked for: a url into the archive is both self-contained (the
        // point of Embed) and cheap (the point of Reference), so there is
        // nothing left for the setting to choose between.
        if (meta.archive) {

            if (!writeArchiveImage(texture, images, imageUuid, asLoaded, entry, meta)) return {};

            entry["threeppChannels"] = images.front().channels();
            meta.images.push_back(entry);
            return imageUuid;
        }

        // A path reference stands in for the whole entry — the pixels are
        // already on disk, in a better format than a re-encoded PNG.
        if (asLoaded && meta.imageStorage == ImageStorage::Reference && canReference(texture)) {
            entry["url"] = meta.reference(texture.sourceFile);
            if (!texture.flipY) entry["flipY"] = false;
            entry["threeppChannels"] = images.front().channels();
            meta.images.push_back(entry);
            return imageUuid;
        }

        if (asLoaded && !isCube && lossyAsPng(images.front())) {
            if (auto original = originalBytes(texture)) {
                entry["url"] = "data:" + mimeType(original->extension) + ";base64," + utils::base64Encode(original->bytes);
                // A data URI decodes with flipY false unless its entry says otherwise.
                if (original->flipY) entry["flipY"] = true;
                entry["threeppChannels"] = images.front().channels();
                meta.images.push_back(entry);
                return imageUuid;
            }
        }

        if (isCube) {
            json urls = json::array();
            for (const auto& image : images) {
                auto url = encodeImageDataUrl(image);
                if (!url) return {};
                urls.push_back(*url);
            }
            entry["url"] = urls;
            entry["threeppChannels"] = images.front().channels();
        } else {
            auto url = encodeImageDataUrl(images.front());
            if (!url) return {};
            entry["url"] = *url;
            entry["threeppChannels"] = images.front().channels();
        }

        meta.images.push_back(entry);

        return imageUuid;
    }

    // A texture's entry without its image.
    json textureEntry(const Texture& texture) {

        json entry;
        entry["uuid"] = texture.uuid();
        entry["name"] = texture.name;

        entry["mapping"] = as_integer(texture.mapping);

        entry["repeat"] = toArray(texture.repeat);
        entry["offset"] = toArray(texture.offset);
        entry["center"] = toArray(texture.center);
        entry["rotation"] = texture.rotation;
        if (texture.channel != 0) entry["channel"] = texture.channel;
        if (!texture.matrixAutoUpdate) {
            json matrix = json::array();
            for (const auto e : texture.matrix.elements) matrix.push_back(noNegativeZero(e));
            entry["threeppMatrix"] = matrix;
        }

        entry["wrap"] = json::array({as_integer(texture.wrapS), as_integer(texture.wrapT)});

        if (const auto* volume = dynamic_cast<const DataTexture3D*>(&texture);
            volume && volume->wrapR != TextureWrapping::ClampToEdge) {
            entry["threeppWrapR"] = as_integer(volume->wrapR);
        }

        entry["format"] = formatToJson(texture.format);
        if (texture.internalFormat) entry["internalFormat"] = *texture.internalFormat;
        entry["type"] = as_integer(texture.type);
        entry["encoding"] = colorSpaceToJsonEncoding(texture.colorSpace);
        // threepp's NoColorSpace has no three.js counterpart; keep the exact
        // value alongside so a threepp -> threepp round-trip is lossless.
        entry["threeppColorSpace"] = as_integer(texture.colorSpace);

        entry["minFilter"] = as_integer(texture.minFilter);
        entry["magFilter"] = as_integer(texture.magFilter);
        entry["anisotropy"] = texture.anisotropy;

        // three.js's flipY asks for the rows to be flipped on upload. threepp's
        // loaders flip while decoding, and the image entry stores the rows the
        // texture holds, so a reader must take them as they are. The order they
        // were decoded with (Texture::flipY: GL's normal-map frame depends on
        // it) rides along under threepp's own name.
        entry["flipY"] = false;
        entry["threeppFlipY"] = texture.flipY;

        entry["unpackAlignment"] = texture.unpackAlignment;

        entry["generateMipmaps"] = texture.generateMipmaps;

        return entry;
    }

    std::string writeTexture(Texture& texture, Meta& meta) {

        const auto [uuid, first] = meta.claim(meta.textureIds, texture, texture.uuid(), "texture", [&](const Texture& other) {
            return textureEntry(other) == textureEntry(texture) &&
                   std::equal(texture.images().begin(), texture.images().end(),
                              other.images().begin(), other.images().end(), sameImage);
        });
        if (!first) return uuid;

        json entry = textureEntry(texture);
        entry["uuid"] = uuid;

        if (meta.imageStorage != ImageStorage::Omit) {

            const bool asLoaded = pixelsAsLoaded(texture);

            // Reference mode is best-effort per texture: one that never came
            // from a file (procedural, or unpacked from inside a .glb) has
            // nothing to point at, so it embeds instead. Say so, because the
            // document is then not as small - or as portable - as asked for.
            if (!meta.archive && meta.imageStorage == ImageStorage::Reference && !(asLoaded && canReference(texture))) {
                meta.warn("texture '" + (texture.name.empty() ? texture.uuid() : texture.name) +
                          "' cannot be referenced - embedded instead");
            }

            const auto imageUuid = writeImage(texture, uuid, asLoaded, meta);
            if (imageUuid.empty()) {
                meta.warn("texture '" + texture.uuid() +
                          "' has no CPU-side image data - written without an image reference");
            } else {
                entry["image"] = imageUuid;
            }
        }

        meta.textures.push_back(entry);

        return uuid;
    }

    void writeTextureSlot(json& data, const char* key, const std::shared_ptr<Texture>& texture, Meta& meta) {

        if (!texture) return;

        data[key] = writeTexture(*texture, meta);
    }

    // ----------------------------------------------------------- materials

    json materialEntry(Material& material, Meta& meta) {

        json data = json::object();
        // An ordered object that grows copies every entry it has so far. A physical
        // material writes 88 before its textures, the most of any.
        data.get_ref<json::object_t&>().reserve(96);
        data["uuid"] = material.uuid();
        data["type"] = material.type();
        if (!material.name.empty()) data["name"] = material.name;

        if (auto* m = utils::typeCast<MaterialWithColor>(&material)) {
            writeColor(data, "color", m->color);
        }
        if (auto* m = utils::typeCast<MaterialWithRoughness>(&material)) {
            data["roughness"] = m->roughness;
            writeTextureSlot(data, "roughnessMap", m->roughnessMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithMetalness>(&material)) {
            data["metalness"] = m->metalness;
            writeTextureSlot(data, "metalnessMap", m->metalnessMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithSheen>(&material)) {
            // r129 wrote a single `sheen` colour. threepp only carries the split
            // sheenColor/sheenRoughness pair of later revisions, so that key is
            // neither written here nor read back by ObjectLoader.
            writeColor(data, "sheenColor", m->sheenColor);
            data["sheenRoughness"] = m->sheenRoughness;
        }
        if (auto* m = utils::typeCast<MaterialWithEmissive>(&material)) {
            writeColor(data, "emissive", m->emissive);
            data["emissiveIntensity"] = m->emissiveIntensity;
            writeTextureSlot(data, "emissiveMap", m->emissiveMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithSpecular>(&material)) {
            writeColor(data, "specular", m->specular);
            data["shininess"] = m->shininess;
        }
        if (auto* m = utils::typeCast<MaterialWithClearcoat>(&material)) {
            data["clearcoat"] = m->clearcoat;
            data["clearcoatRoughness"] = m->clearcoatRoughness;
            writeTextureSlot(data, "clearcoatMap", m->clearcoatMap, meta);
            writeTextureSlot(data, "clearcoatRoughnessMap", m->clearcoatRoughnessMap, meta);
            if (m->clearcoatNormalMap) {
                writeTextureSlot(data, "clearcoatNormalMap", m->clearcoatNormalMap, meta);
                data["clearcoatNormalScale"] = toArray(m->clearcoatNormalScale);
            }
        }
        if (auto* m = utils::typeCast<MaterialWithTransmission>(&material)) {
            data["transmission"] = m->transmission;
            data["ior"] = m->ior;
            data["dispersion"] = m->dispersion;
            writeTextureSlot(data, "transmissionMap", m->transmissionMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithThickness>(&material)) {
            data["thickness"] = m->thickness;
            writeTextureSlot(data, "thicknessMap", m->thicknessMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithAttenuation>(&material)) {
            data["attenuationDistance"] = m->attenuationDistance;
            writeColor(data, "attenuationColor", m->attenuationColor);
            data["scatterDistance"] = m->scatterDistance;
            writeColor(data, "scatterColor", m->scatterColor);
        }
        if (auto* m = utils::typeCast<MaterialWithIridescence>(&material)) {
            data["iridescence"] = m->iridescence;
            data["iridescenceIOR"] = m->iridescenceIOR;
            data["iridescenceThicknessNm"] = m->iridescenceThicknessNm;
        }
        if (auto* m = utils::typeCast<MaterialWithPbrSpecular>(&material)) {
            data["specularIntensity"] = m->specularIntensity;
            writeColor(data, "specularColor", m->specularColor);
        }
        if (auto* m = utils::typeCast<MaterialWithMap>(&material)) {
            writeTextureSlot(data, "map", m->map, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithMatCap>(&material)) {
            writeTextureSlot(data, "matcap", m->matcap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithAlphaMap>(&material)) {
            writeTextureSlot(data, "alphaMap", m->alphaMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithLightMap>(&material)) {
            writeTextureSlot(data, "lightMap", m->lightMap, meta);
            data["lightMapIntensity"] = m->lightMapIntensity;
        }
        if (auto* m = utils::typeCast<MaterialWithAoMap>(&material)) {
            writeTextureSlot(data, "aoMap", m->aoMap, meta);
            data["aoMapIntensity"] = m->aoMapIntensity;
        }
        if (auto* m = utils::typeCast<MaterialWithBumpMap>(&material)) {
            writeTextureSlot(data, "bumpMap", m->bumpMap, meta);
            data["bumpScale"] = m->bumpScale;
        }
        if (auto* m = utils::typeCast<MaterialWithNormalMap>(&material)) {
            writeTextureSlot(data, "normalMap", m->normalMap, meta);
            data["normalMapType"] = as_integer(m->normalMapType);
            data["normalScale"] = toArray(m->normalScale);
        }
        if (auto* m = utils::typeCast<MaterialWithDisplacementMap>(&material)) {
            writeTextureSlot(data, "displacementMap", m->displacementMap, meta);
            data["displacementScale"] = m->displacementScale;
            data["displacementBias"] = m->displacementBias;
        }
        // threepp extensions with no three.js counterpart. Namespaced so a
        // three.js reader ignores them and a threepp round-trip stays lossless.
        if (auto* m = utils::typeCast<MaterialWithDetailMap>(&material)) {
            writeTextureSlot(data, "threeppDetailMap", m->detailMap, meta);
            data["threeppDetailRepeat"] = m->detailRepeat;
            data["threeppDetailStrength"] = m->detailStrength;
            writeTextureSlot(data, "threeppDetailNormalMap", m->detailNormalMap, meta);
            data["threeppDetailNormalScale"] = m->detailNormalScale;
            data["threeppDetailRoughStrength"] = m->detailRoughStrength;
        }
        if (auto* m = utils::typeCast<MaterialWithTerrainMaps>(&material)) {
            writeTextureSlot(data, "threeppTerrainWeightMap", m->terrainWeightMap, meta);
            writeTextureSlot(data, "threeppTerrainNormalMap", m->terrainNormalMap, meta);
            for (int i = 0; i < MaterialWithTerrainMaps::kTerrainBands; i++) {
                const auto suffix = std::to_string(i);
                writeTextureSlot(data, ("threeppTerrainBandAlbedo" + suffix).c_str(), m->terrainBandAlbedo[i], meta);
                writeTextureSlot(data, ("threeppTerrainBandNormalRough" + suffix).c_str(), m->terrainBandNormalRough[i], meta);
            }
            data["threeppTerrainBandRepeat"] = m->terrainBandRepeat;
            data["threeppTerrainBandRoughness"] = m->terrainBandRoughness;
            data["threeppTerrainBandStrength"] = m->terrainBandStrength;
            data["threeppTerrainBandNormalScale"] = m->terrainBandNormalScale;
            data["threeppTerrainBandRoughStrength"] = m->terrainBandRoughStrength;
            data["threeppTerrainHeightBlend"] = m->terrainHeightBlend;
            json farTint = json::array();
            for (const auto& c : m->terrainBandFarTint) {
                farTint.push_back(c.r);
                farTint.push_back(c.g);
                farTint.push_back(c.b);
            }
            data["threeppTerrainBandFarTint"] = farTint;
            data["threeppTerrainFarStart"] = m->terrainFarStart;
            data["threeppTerrainFarEnd"] = m->terrainFarEnd;
        }
        if (auto* m = utils::typeCast<MaterialWithTranslucency>(&material)) {
            data["threeppTranslucency"] = m->translucency;
            writeColor(data, "threeppTranslucencyColor", m->translucencyColor);
        }
        if (auto* m = utils::typeCast<MaterialWithHair>(&material)) {
            if (m->hair != 0) data["threeppHair"] = m->hair;
        }
        if (auto* m = utils::typeCast<MaterialWithSkin>(&material)) {
            if (m->skin != 0) data["threeppSkin"] = m->skin;
            if (m->skinScatter != 1) data["threeppSkinScatter"] = m->skinScatter;
        }
        if (auto* m = utils::typeCast<MaterialWithPlanarReflection>(&material)) {
            if (m->planarReflectionDistortion != 2) data["threeppPlanarReflectionDistortion"] = m->planarReflectionDistortion;
        }
        if (auto* m = utils::typeCast<MaterialWithSpecularMap>(&material)) {
            writeTextureSlot(data, "specularMap", m->specularMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithEnvMap>(&material)) {
            writeTextureSlot(data, "envMap", m->envMap, meta);
            data["envMapIntensity"] = m->envMapIntensity;
        }
        if (auto* m = utils::typeCast<MaterialWithReflectivity>(&material)) {
            data["reflectivity"] = m->reflectivity;
        }
        if (auto* m = utils::typeCast<MaterialWithRefractionRatio>(&material)) {
            data["refractionRatio"] = m->refractionRatio;
        }
        if (auto* m = utils::typeCast<MaterialWithCombine>(&material)) {
            data["combine"] = as_integer(m->combine);
        }
        if (auto* m = utils::typeCast<MaterialWithGradientMap>(&material)) {
            writeTextureSlot(data, "gradientMap", m->gradientMap, meta);
        }
        if (auto* m = utils::typeCast<MaterialWithSize>(&material)) {
            data["size"] = m->size;
            data["sizeAttenuation"] = m->sizeAttenuation;
        }
        if (auto* m = utils::typeCast<MaterialWithLineWidth>(&material)) {
            data["linewidth"] = m->linewidth;
        }
        if (auto* m = utils::typeCast<LineDashedMaterial>(&material)) {
            data["dashSize"] = m->dashSize;
            data["gapSize"] = m->gapSize;
            data["scale"] = m->scale;
        }
        if (auto* m = utils::typeCast<MaterialWithRotation>(&material)) {
            data["rotation"] = m->rotation;
        }
        if (auto* m = utils::typeCast<MaterialWithWireframe>(&material)) {
            data["wireframe"] = m->wireframe;
            data["wireframeLinewidth"] = m->wireframeLinewidth;
        }
        if (auto* m = utils::typeCast<MaterialWithFlatShading>(&material)) {
            data["flatShading"] = m->flatShading;
        }
        if (auto* m = utils::typeCast<MaterialWithMorphTargets>(&material)) {
            // r129 keys. The GL program compiles morph support from these
            // flags, so losing them freezes a morphing mesh on reload.
            data["morphTargets"] = m->morphTargets;
            data["morphNormals"] = m->morphNormals;
        }
        if (auto* m = utils::typeCast<MaterialWithVertexTangents>(&material)) {
            data["vertexTangents"] = m->vertexTangents;
        }
        if (auto* m = utils::typeCast<MaterialWithDepthPacking>(&material)) {
            data["depthPacking"] = as_integer(m->depthPacking);
        }
        if (auto* m = utils::typeCast<MaterialWithClipping>(&material)) {
            data["clipping"] = m->clipping;
        }
        if (auto* m = utils::typeCast<MaterialWithLights>(&material)) {
            data["lights"] = m->lights;
        }
        if (auto* m = utils::typeCast<MaterialWithDefines>(&material)) {
            if (!m->defines.empty()) {
                json defines = json::object();
                for (const auto& k : sortedKeys(m->defines)) defines[k] = m->defines.at(k);
                data["defines"] = defines;
            }
        }
        if (auto* m = utils::typeCast<ShaderMaterial>(&material)) {
            data["vertexShader"] = m->vertexShader;
            data["fragmentShader"] = m->fragmentShader;
        }

        // base Material state
        data["blending"] = as_integer(material.blending);
        data["side"] = as_integer(material.side);
        data["vertexColors"] = material.vertexColors;
        data["opacity"] = material.opacity;
        data["transparent"] = material.transparent;
        data["fog"] = material.fog;

        data["blendSrc"] = as_integer(material.blendSrc);
        data["blendDst"] = as_integer(material.blendDst);
        data["blendEquation"] = as_integer(material.blendEquation);
        if (material.blendSrcAlpha) data["blendSrcAlpha"] = as_integer(*material.blendSrcAlpha);
        if (material.blendDstAlpha) data["blendDstAlpha"] = as_integer(*material.blendDstAlpha);
        if (material.blendEquationAlpha) data["blendEquationAlpha"] = as_integer(*material.blendEquationAlpha);

        data["depthFunc"] = as_integer(material.depthFunc);
        data["depthTest"] = material.depthTest;
        data["depthWrite"] = material.depthWrite;
        data["colorWrite"] = material.colorWrite;

        data["stencilWrite"] = material.stencilWrite;
        data["stencilWriteMask"] = material.stencilWriteMask;
        data["stencilFunc"] = as_integer(material.stencilFunc);
        data["stencilRef"] = material.stencilRef;
        data["stencilFuncMask"] = material.stencilFuncMask;
        data["stencilFail"] = as_integer(material.stencilFail);
        data["stencilZFail"] = as_integer(material.stencilZFail);
        data["stencilZPass"] = as_integer(material.stencilZPass);

        if (material.shadowSide) data["shadowSide"] = as_integer(*material.shadowSide);

        if (!material.clippingPlanes.empty()) {
            json planes = json::array();
            for (const auto& plane : material.clippingPlanes) {
                planes.push_back(json{{"normal", toArray(plane.normal)}, {"constant", plane.constant}});
            }
            data["clippingPlanes"] = planes;
        }
        if (material.clipIntersection) data["clipIntersection"] = true;
        if (material.clipShadows) data["clipShadows"] = true;

        data["polygonOffset"] = material.polygonOffset;
        data["polygonOffsetFactor"] = material.polygonOffsetFactor;
        data["polygonOffsetUnits"] = material.polygonOffsetUnits;

        data["dithering"] = material.dithering;
        data["alphaTest"] = material.alphaTest;
        data["alphaToCoverage"] = material.alphaToCoverage;
        data["alphaHash"] = material.alphaHash;
        data["forceSinglePass"] = material.forceSinglePass;
        data["premultipliedAlpha"] = material.premultipliedAlpha;

        data["visible"] = material.visible;
        data["toneMapped"] = material.toneMapped;

        // threepp extension: a Vulkan temporal-pass hint, no three.js counterpart.
        // Only written when set, so the common case costs no bytes.
        if (material.textureAnimatedHint) data["threeppTextureAnimatedHint"] = true;

        return data;
    }

    std::string writeMaterial(Material& material, Meta& meta) {

        const auto [uuid, first] = meta.claim(meta.materialIds, material, material.uuid(), "material", [&](Material& other) {
            return materialEntry(other, meta) == materialEntry(material, meta);
        });
        if (!first) return uuid;

        json data = materialEntry(material, meta);
        data["uuid"] = uuid;
        meta.materials.push_back(data);

        if (auto* m = dynamic_cast<ShaderMaterial*>(&material); m && !m->uniforms.empty()) {
            // Uniform values are a deep, backend-flavoured variant; three.js
            // serializes them but threepp defers (see ObjectLoader docs).
            meta.warn("ShaderMaterial '" + material.uuid() + "': uniforms are not serialized");
        }

        return uuid;
    }

    // ---------------------------------------------------------- geometries

    // Where an attribute's numbers go in archive mode: one binary section per
    // geometry, named by the geometry's uuid, holding every attribute and the
    // index back to back. The JSON keeps the schema (type, itemSize,
    // normalized) and gains an offset into that section instead of an array of
    // numbers — glTF's arrangement, and for glTF's reason: parsing a million
    // JSON numbers costs orders of magnitude more than a memcpy.
    struct BinarySink {

        std::vector<unsigned char>& blob;
        const std::string& url;
    };

    // The bytes are the host's, unswapped. Every platform threepp builds for is
    // little-endian; a byte-swapping path nothing exercises would be a liability
    // rather than portability, so the assumption is asserted instead of coded
    // around.
    static_assert(std::endian::native == std::endian::little,
                  "the scene archive's binary sections are little-endian");

    // Writes the backing store verbatim. array() returns the STORED scalars, not
    // the denormalized ones, which is exactly what three.js expects next to a
    // `normalized` flag - so nothing is decoded on the way out.
    template<class T>
    bool storeAttributeArray(const BufferAttribute& attribute, json& data, BinarySink* sink) {

        const auto* typed = dynamic_cast<const TypedBufferAttribute<T>*>(&attribute);
        if (!typed) return false;

        // An interleaved attribute stands in a buffer it shares; only its own
        // numbers are written.
        std::vector<T> own;
        const auto items = typed->items();
        const auto itemSize = static_cast<std::size_t>(attribute.itemSize());
        const bool interleaved = items.stride != itemSize;
        if (interleaved) {
            own.reserve(items.count * itemSize);
            for (std::size_t i = 0; i < items.count; ++i) {
                const T* item = items.data + i * items.stride;
                own.insert(own.end(), item, item + itemSize);
            }
        }
        const auto& array = interleaved ? own : typed->array();

        if (!sink) {

            data["array"] = array;
            return true;
        }

        // Padded to 4 before the section starts, not after it ends, so a
        // trailing section cannot leave the blob longer than its own contents.
        // Every type here is 1, 2 or 4 bytes wide, so this is alignment enough
        // for a reader that memcpys.
        while (sink->blob.size() % 4 != 0) sink->blob.push_back(0);

        const auto bytes = array.size() * sizeof(T);

        data["url"] = sink->url;
        data["byteOffset"] = sink->blob.size();
        data["byteLength"] = bytes;

        const auto* first = reinterpret_cast<const unsigned char*>(array.data());
        sink->blob.insert(sink->blob.end(), first, first + bytes);

        return true;
    }

    json writeAttribute(const BufferAttribute& attribute, BinarySink* sink = nullptr) {

        json data;
        data["itemSize"] = attribute.itemSize();
        // Load-bearing since compressAttributes() landed: for the narrow integer
        // types this flag is what declares the [0,1]/[-1,1] mapping. Dropping it
        // turns a normal or a UV attribute into garbage on reload.
        data["normalized"] = attribute.normalized();
        data["type"] = attributeTypeToArrayName(attribute.type());

        bool stored = false;
        switch (attribute.type()) {
            case AttributeType::Float: stored = storeAttributeArray<float>(attribute, data, sink); break;
            case AttributeType::UInt32: stored = storeAttributeArray<unsigned int>(attribute, data, sink); break;
            case AttributeType::UInt16: stored = storeAttributeArray<std::uint16_t>(attribute, data, sink); break;
            case AttributeType::Int16: stored = storeAttributeArray<std::int16_t>(attribute, data, sink); break;
            case AttributeType::UInt8: stored = storeAttributeArray<std::uint8_t>(attribute, data, sink); break;
            case AttributeType::Int8: stored = storeAttributeArray<std::int8_t>(attribute, data, sink); break;
        }

        if (!stored) return json();

        if (attribute.getUsage() != DrawUsage::Static) {
            data["usage"] = as_integer(attribute.getUsage());
        }

        return data;
    }

    // Returns true when `geometry` was written in three.js' compact parametric
    // form, false when the caller should fall back to the universal data form.
    bool writeParametricGeometry(const BufferGeometry& geometry, json& data) {

        if (const auto* g = dynamic_cast<const BoxGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["width"] = p.width;
            data["height"] = p.height;
            data["depth"] = p.depth;
            data["widthSegments"] = p.widthSegments;
            data["heightSegments"] = p.heightSegments;
            data["depthSegments"] = p.depthSegments;
            return true;
        }
        if (const auto* g = dynamic_cast<const SphereGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["widthSegments"] = p.widthSegments;
            data["heightSegments"] = p.heightSegments;
            data["phiStart"] = p.phiStart;
            data["phiLength"] = p.phiLength;
            data["thetaStart"] = p.thetaStart;
            data["thetaLength"] = p.thetaLength;
            return true;
        }
        if (const auto* g = dynamic_cast<const PlaneGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["width"] = p.width;
            data["height"] = p.height;
            data["widthSegments"] = p.widthSegments;
            data["heightSegments"] = p.heightSegments;
            return true;
        }
        if (const auto* g = dynamic_cast<const ConeGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["height"] = p.height;
            data["radialSegments"] = p.radialSegments;
            data["heightSegments"] = p.heightSegments;
            data["openEnded"] = p.openEnded;
            data["thetaStart"] = p.thetaStart;
            data["thetaLength"] = p.thetaLength;
            return true;
        }
        if (const auto* g = dynamic_cast<const CylinderGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radiusTop"] = p.radiusTop;
            data["radiusBottom"] = p.radiusBottom;
            data["height"] = p.height;
            data["radialSegments"] = p.radialSegments;
            data["heightSegments"] = p.heightSegments;
            data["openEnded"] = p.openEnded;
            data["thetaStart"] = p.thetaStart;
            data["thetaLength"] = p.thetaLength;
            return true;
        }
        if (const auto* g = dynamic_cast<const CircleGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["segments"] = p.segments;
            data["thetaStart"] = p.thetaStart;
            data["thetaLength"] = p.thetaLength;
            return true;
        }
        if (const auto* g = dynamic_cast<const RingGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["innerRadius"] = p.innerRadius;
            data["outerRadius"] = p.outerRadius;
            data["thetaSegments"] = p.thetaSegments;
            data["phiSegments"] = p.phiSegments;
            data["thetaStart"] = p.thetaStart;
            data["thetaLength"] = p.thetaLength;
            return true;
        }
        if (const auto* g = dynamic_cast<const TorusKnotGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["tube"] = p.tube;
            data["tubularSegments"] = p.tubularSegments;
            data["radialSegments"] = p.radialSegments;
            data["p"] = p.p;
            data["q"] = p.q;
            return true;
        }
        if (const auto* g = dynamic_cast<const TorusGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["tube"] = p.tube;
            data["radialSegments"] = p.radialSegments;
            data["tubularSegments"] = p.tubularSegments;
            data["arc"] = p.arc;
            return true;
        }
        if (const auto* g = dynamic_cast<const CapsuleGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            data["radius"] = p.radius;
            data["length"] = p.length;
            data["capSegments"] = p.capSegments;
            data["radialSegments"] = p.radialSegments;
            return true;
        }
        if (const auto* g = dynamic_cast<const PolyhedronGeometry*>(&geometry)) {
            // Icosahedron/Octahedron: three.js serializes radius + detail.
            data["radius"] = g->radius;
            data["detail"] = g->detail;
            return true;
        }
        if (const auto* g = dynamic_cast<const LatheGeometry*>(&geometry)) {
            const auto& p = g->parameters;
            json points = json::array();
            for (const auto& pt : p.points) points.push_back(json{{"x", pt.x}, {"y", pt.y}});
            data["points"] = points;
            data["segments"] = p.segments;
            data["phiStart"] = p.phiStart;
            data["phiLength"] = p.phiLength;
            return true;
        }

        return false;
    }

    bool sameAttribute(const BufferAttribute& a, const BufferAttribute& b) {

        if (a.type() != b.type() || a.itemSize() != b.itemSize() || a.normalized() != b.normalized()) return false;

        const auto sameArray = [&]<class T>(const T&) {
            const auto* x = dynamic_cast<const TypedBufferAttribute<T>*>(&a);
            const auto* y = dynamic_cast<const TypedBufferAttribute<T>*>(&b);
            return x && y && x->array() == y->array();
        };
        switch (a.type()) {
            case AttributeType::Float: return sameArray(float{});
            case AttributeType::UInt32: return sameArray(0u);
            case AttributeType::UInt16: return sameArray(std::uint16_t{});
            case AttributeType::Int16: return sameArray(std::int16_t{});
            case AttributeType::UInt8: return sameArray(std::uint8_t{});
            case AttributeType::Int8: return sameArray(std::int8_t{});
        }
        return false;
    }

    // Attributes, index, groups and morph targets.
    bool sameContents(const BufferGeometry& a, const BufferGeometry& b) {

        if (a.getAttributes().size() != b.getAttributes().size()) return false;
        for (const auto& [name, attribute] : a.getAttributes()) {
            const auto* other = b.getAttribute(name);
            if (!other || !sameAttribute(*attribute, *other)) return false;
        }

        const auto* index = a.getIndex();
        const auto* otherIndex = b.getIndex();
        if (!index != !otherIndex || (index && index->array() != otherIndex->array())) return false;

        if (!std::equal(a.groups.begin(), a.groups.end(), b.groups.begin(), b.groups.end(), [](const auto& g, const auto& h) {
                return g.start == h.start && g.count == h.count && g.materialIndex == h.materialIndex;
            })) return false;

        const auto morphs = [](const BufferGeometry& g) {
            std::map<std::string, std::vector<const BufferAttribute*>> out;
            for (const auto& [name, targets] : g.getMorphAttributes()) {
                for (const auto& target : targets) out[name].push_back(target.get());
            }
            return out;
        };
        if (a.getMorphAttributes().empty() && b.getMorphAttributes().empty()) return true;
        const auto mine = morphs(a), others = morphs(b);
        return std::equal(mine.begin(), mine.end(), others.begin(), others.end(), [](const auto& x, const auto& y) {
            return x.first == y.first && std::equal(x.second.begin(), x.second.end(), y.second.begin(), y.second.end(),
                                                    [](const auto* p, const auto* q) { return sameAttribute(*p, *q); });
        });
    }

    // Whether a geometry is still what its parameters build: a translate(), a
    // heightfield written into a plane or an attribute added to a sphere is not
    // in them. Nothing on the geometry records an edit, so it is compared with
    // one built anew, which geometries of the same parameters share.
    bool asBuilt(const BufferGeometry& geometry, const json& parameters, Meta& meta) {

        auto& built = meta.built[geometry.type()];
        if (!built.geometry || built.parameters != parameters) {
            built = {parameters, parseParametricGeometry(geometry.type(), nlohmann::json(parameters))};
        }
        return built.geometry && sameContents(geometry, *built.geometry);
    }

    std::string writeGeometry(BufferGeometry& geometry, Meta& meta) {

        const auto [uuid, first] = meta.claim(meta.geometryIds, geometry, geometry.uuid, "geometry", [&](const BufferGeometry& other) {
            json parameters, otherParameters;
            writeParametricGeometry(geometry, parameters);
            writeParametricGeometry(other, otherParameters);
            return geometry.type() == other.type() && geometry.name == other.name && parameters == otherParameters &&
                   geometry.drawRange.start == other.drawRange.start && geometry.drawRange.count == other.drawRange.count &&
                   sameContents(geometry, other);
        });
        if (!first) return uuid;

        json data;
        data["uuid"] = uuid;
        data["type"] = geometry.type();
        if (!geometry.name.empty()) data["name"] = geometry.name;

        if (const auto& range = geometry.drawRange; range.start != 0 || range.count < std::numeric_limits<int>::max() / 2) {
            data["threeppDrawRange"] = json::array({range.start, range.count});
        }

        if (json parameters; writeParametricGeometry(geometry, parameters) && asBuilt(geometry, parameters, meta)) {

            data.update(parameters);
            meta.geometries.push_back(data);
            return uuid;
        }

        // Universal data form. `type` stays whatever the class reports; a
        // three.js reader falls back to BufferGeometry for unknown types.
        data["type"] = "BufferGeometry";
        if (geometry.type() != "BufferGeometry") data["threeppType"] = geometry.type();

        json inner;
        inner["attributes"] = json::object();

        // One section per geometry, named by uuid — which the exporter and the
        // loader both keep verbatim, so the name is stable across a round trip
        // and two saves of the same scene name the same member.
        std::vector<unsigned char> blob;
        const std::string url = std::string(archiveBufferDir) + uuid + ".bin";
        BinarySink sink{blob, url};
        BinarySink* const into = meta.archive ? &sink : nullptr;

        // The host-side index is always uint32 (BufferGeometry::index_ is an
        // IntBufferAttribute); the uint16 index buffers added in dce8acbb are a
        // Vulkan device-side packing that never reaches this layer. Derived from
        // type() regardless, so this stays correct if that ever changes.
        if (const auto* index = geometry.getIndex()) {
            json idx;
            idx["type"] = attributeTypeToArrayName(index->type());
            storeAttributeArray<unsigned int>(*index, idx, into);
            inner["index"] = idx;
        }

        for (const auto& name : sortedKeys(geometry.getAttributes())) {
            auto entry = writeAttribute(*geometry.getAttributes().at(name), into);
            if (entry.is_null()) {
                meta.warn("geometry '" + geometry.uuid + "': skipping attribute '" + name +
                          "' (unsupported array type)");
                continue;
            }
            inner["attributes"][name] = entry;
        }

        if (!geometry.getMorphAttributes().empty()) {
            json morph = json::object();
            for (const auto& name : sortedKeys(geometry.getMorphAttributes())) {
                json arr = json::array();
                for (const auto& attribute : geometry.getMorphAttributes().at(name)) {
                    auto entry = writeAttribute(*attribute, into);
                    if (!entry.is_null()) arr.push_back(entry);
                }
                morph[name] = arr;
            }
            inner["morphAttributes"] = morph;
            inner["morphTargetsRelative"] = geometry.morphTargetsRelative;
        }

        if (!geometry.groups.empty()) {
            json groups = json::array();
            for (const auto& g : geometry.groups) {
                groups.push_back(json{{"start", g.start}, {"count", g.count}, {"materialIndex", g.materialIndex}});
            }
            inner["groups"] = groups;
        }

        if (geometry.boundingSphere) {
            inner["boundingSphere"] = json{
                    {"center", json::array({geometry.boundingSphere->center.x,
                                            geometry.boundingSphere->center.y,
                                            geometry.boundingSphere->center.z})},
                    {"radius", geometry.boundingSphere->radius}};
        }

        data["data"] = inner;

        // Empty when every attribute was skipped, and then there is nothing to
        // point a url at either — the entry would only be a name in the
        // directory promising bytes no attribute asks for.
        if (into && !blob.empty()) meta.archive->add(url, std::move(blob));

        meta.geometries.push_back(data);

        return uuid;
    }

    // ----------------------------------------------------------- animations

    json writeTrack(const KeyframeTrack& track) {

        json data;
        data["name"] = track.getName();
        data["times"] = track.getTimes();
        data["values"] = track.getValues();
        data["interpolation"] = interpolationToJson(track.getInterpolation());
        data["type"] = track.ValueTypeName();

        return data;
    }

    json animationEntry(const AnimationClip& clip) {

        json data;
        data["uuid"] = clip.uuid();
        data["name"] = clip.name();
        data["duration"] = clip.getDuration();
        data["blendMode"] = blendModeToJson(clip.blendMode);

        json tracks = json::array();
        for (const auto& track : clip.getTracks()) {
            if (track) tracks.push_back(writeTrack(*track));
        }
        data["tracks"] = tracks;

        return data;
    }

    std::string writeAnimation(const AnimationClip& clip, Meta& meta) {

        const auto [uuid, first] = meta.claim(meta.clipIds, clip, clip.uuid(), "animation clip", [&](const AnimationClip& other) {
            return animationEntry(other) == animationEntry(clip);
        });
        if (!first) return uuid;

        json data = animationEntry(clip);
        data["uuid"] = uuid;
        meta.animations.push_back(data);

        return uuid;
    }

    // ------------------------------------------------------------ skeletons

    json skeletonEntry(const Skeleton& skeleton, const Meta& meta) {

        json data;
        data["uuid"] = skeleton.uuid();

        json bones = json::array();
        for (const auto& bone : skeleton.bones) {
            if (bone) bones.push_back(meta.nodeId(*bone));
        }
        data["bones"] = bones;

        json inverses = json::array();
        for (const auto& m : skeleton.boneInverses) {
            inverses.push_back(toArray(m));
        }
        data["boneInverses"] = inverses;

        return data;
    }

    std::string writeSkeleton(Skeleton& skeleton, Meta& meta) {

        const auto [uuid, first] = meta.claim(meta.skeletonIds, skeleton, skeleton.uuid(), "skeleton", [&](const Skeleton& other) {
            return skeletonEntry(other, meta) == skeletonEntry(skeleton, meta);
        });
        if (!first) return uuid;

        json data = skeletonEntry(skeleton, meta);
        data["uuid"] = uuid;
        meta.skeletons.push_back(data);

        return uuid;
    }

    // -------------------------------------------------- linked asset subtrees

    // Pre-order walk of everything below `root`, matching the order ObjectLoader
    // will see when it re-imports the asset and walks the result the same way.
    // The root itself is excluded: its own fields are written as the ordinary
    // object entry and transplanted onto the re-import.
    void forEachDescendant(Object3D& root, const std::function<void(Object3D&)>& visit) {

        for (auto* child : root.children) {
            if (!child) continue;
            visit(*child);
            forEachDescendant(*child, visit);
        }
    }

    // The per-node edits that survive a re-import. Geometry, materials and
    // textures are deliberately not here — those come back from the asset file,
    // which is the whole point of referencing it. Everything a scene editor
    // routinely changes about an imported node without touching its mesh is.
    //
    // The built-in model is the exception for materials: it is linked to without
    // the user asking for links, so a recoloured one has to come back recoloured.
    json writeAssetOverrides(Object3D& root, Meta& meta, bool withMaterials) {

        json nodes = json::array();

        int index = 0;
        forEachDescendant(root, [&](Object3D& node) {
            const int i = index++;

            json entry;
            // Written unconditionally: it is what tells a reader that the asset
            // still has the shape the document was saved against.
            entry["i"] = i;
            entry["name"] = node.name;

            writeTransform(entry, node);
            writeNodeState(entry, node);

            if (!node.visible) entry["visible"] = false;
            if (node.castShadow) entry["castShadow"] = true;
            if (node.receiveShadow) entry["receiveShadow"] = true;
            if (!node.frustumCulled) entry["frustumCulled"] = false;
            if (node.renderOrder != 0) entry["renderOrder"] = node.renderOrder;
            if (node.layers.mask() != 1) entry["layers"] = node.layers.mask();
            if (!node.userData.empty()) entry["userData"] = writeUserData(node.userData, meta);
            if (withMaterials && node.is<Mesh>()) {
                if (const auto material = node.material()) entry["material"] = writeMaterial(*material, meta);
            }

            nodes.push_back(entry);
        });

        return nodes;
    }

    // Whether a copy of the built-in model still has the nodes it came with. With
    // something hung on a hand, or a part taken off, a link would lose the edit.
    bool builtinIntact(Object3D& root) {

        static const std::vector<std::string> names = [] {
            std::vector<std::string> out;
            const auto original = HumanoidModel::create();
            forEachDescendant(*original, [&](Object3D& node) { out.push_back(node.name); });
            return out;
        }();

        std::size_t i = 0;
        bool same = true;
        forEachDescendant(root, [&](Object3D& node) {
            same = same && i < names.size() && node.name == names[i];
            ++i;
        });
        return same && i == names.size();
    }

    // ------------------------------------------------------- articulation

    // A Robot is an ordinary Object3D hierarchy plus a joint table: which node
    // each joint drives, on what axis, between what limits, and what that node's
    // transform is with the joint at zero. Not one bit of that is derivable from
    // the transforms the rest of the document carries, so without this block the
    // only way to get a saved robot moving again is to re-import its URDF — and
    // that rebuilds the subtree from the file, discarding anything authored into
    // it (a camera bolted to the wrist, a collider deleted, a material
    // retouched). Writing the table down is what makes a robot a normal part of
    // the document rather than a live view of a file.
    //
    // Nodes are referenced by uuid, which the loader preserves, so the block
    // survives anything that keeps identities — including the play copy.
    // Ignored by three.js and by any older threepp: they read the same
    // hierarchy, just frozen, exactly as they did before this existed.
    json writeArticulation(Robot& robot, const Meta& meta) {

        json out;
        // The resolved link, not "" for the default: the default is derived
        // (the deepest leaf), and pinning it here means a later change to that
        // derivation cannot silently re-aim an existing document's IK.
        out["endEffector"] = robot.endEffectorLink();

        json links = json::array();
        for (const auto& link : robot.links()) {
            if (link) links.push_back(meta.nodeId(*link));
        }
        out["links"] = links;

        json joints = json::array();

        const auto& nodes = robot.jointNodes();
        const auto& infos = robot.jointInfos();
        // Copied once, and bounds-checked below rather than read through
        // getJointValue: on a Robot assembled by hand but never finalize()d the
        // value vector is still empty, and an exporter must not crash on a
        // malformed scene — the pose it cannot read is simply not written.
        const auto values = robot.jointValues();

        for (std::size_t i = 0; i < nodes.size() && i < infos.size(); ++i) {

            if (!nodes[i]) continue;
            const auto& info = infos[i];

            json entry;
            entry["node"] = meta.nodeId(*nodes[i]);
            entry["name"] = info.name;
            entry["type"] = info.type == Robot::JointType::Revolute    ? "revolute"
                            : info.type == Robot::JointType::Prismatic ? "prismatic"
                                                                       : "fixed";
            entry["axis"] = json::array({noNegativeZero(info.axis.x),
                                         noNegativeZero(info.axis.y),
                                         noNegativeZero(info.axis.z)});
            entry["parent"] = info.parent;
            entry["child"] = info.child;
            // Absent means unlimited, which is a URDF continuous joint and not
            // the same thing as a limit of zero.
            if (info.range) {
                entry["limit"] = json::array({info.range->min, info.range->max});
            }
            if (info.maxSpeed) entry["maxSpeed"] = *info.maxSpeed;

            const auto [position, rotation] = robot.jointRestPose(i);
            entry["rest"] = json::array({noNegativeZero(position.x),
                                         noNegativeZero(position.y),
                                         noNegativeZero(position.z),
                                         noNegativeZero(rotation.x),
                                         noNegativeZero(rotation.y),
                                         noNegativeZero(rotation.z),
                                         noNegativeZero(rotation.w)});

            // Fixed joints have no DOF slot and so no value to carry.
            if (const int dof = robot.jointDof(i);
                dof >= 0 && static_cast<std::size_t>(dof) < values.size()) {
                entry["value"] = values[static_cast<std::size_t>(dof)];
            }

            joints.push_back(entry);
        }
        out["joints"] = joints;

        return out;
    }

    // ------------------------------------------------ linked assets in an archive

    // Copies every linked asset the archive is allowed to carry into it, and
    // records the entry name each source got. Runs before the object walk: the
    // names are numbered over the scene's sorted sources, so they cannot be
    // decided one subtree at a time.
    //
    // A source that is already an archive entry (the "<archive>|<entry>" mark of
    // an earlier load) keeps the name it had. That is what makes re-saving a
    // loaded archive produce the same bytes rather than a renumbered copy, and
    // it is safe over the file being read: ZipWriter builds in memory and
    // renames a temp file over the target, so the old archive stays whole and
    // readable for the whole export.
    void writeArchiveAssets(Object3D& root, Meta& meta) {

        std::set<std::string> sources;
        root.traverse([&](Object3D& object) {
            if (const auto asset = assetSource(object); !asset.empty()) {
                sources.insert(utils::pathToUtf8(asset));
            }
        });

        std::size_t index = 0;
        std::unordered_set<std::string> taken;
        for (const auto& source : sources) {

            const auto n = index++;
            if (!travelsInArchive(source)) continue;

            std::string archivePath, entryName;
            const bool fromArchive = splitArchiveAsset(source, archivePath, entryName);

            std::optional<std::vector<unsigned char>> bytes;
            if (fromArchive) {

                try {

                    ZipReader reader{utils::pathFromUtf8(archivePath)};
                    if (reader.has(entryName)) bytes = reader.read(entryName);

                } catch (const std::exception&) {
                    // Gone, or no longer an archive. The subtree is embedded
                    // instead and writeObject says so, which is the same answer
                    // a missing file gets.
                }

            } else {

                bytes = utils::readFileBytes(utils::pathFromUtf8(source));
            }

            if (!bytes) continue;

            // The numbered name only has to be unique and stable; a retained one
            // that some other source already claimed falls back to it.
            const auto filename = utils::pathToUtf8(utils::pathFromUtf8(fromArchive ? entryName : source).filename());
            auto name = std::string(archiveAssetDir) + std::to_string(n) + "_" + filename;
            if (fromArchive && !taken.contains(entryName)) name = entryName;

            taken.insert(name);
            meta.archive->add(name, std::move(*bytes));
            meta.assetEntries[source] = name;
        }
    }

    // -------------------------------------------------------------- objects

    // Skeletons and light targets name their nodes by uuid, and an archive
    // names a splat cloud's file by it. Of two nodes that share one (a file
    // loaded twice into a scene), the second such gets one of its own.
    void nameNodes(Object3D& root, Meta& meta) {

        std::unordered_set<const Object3D*> aimedAt;
        root.traverse([&](Object3D& o) {
            if (const auto* light = dynamic_cast<const LightWithTarget*>(&o)) aimedAt.insert(&light->target());
        });

        std::unordered_set<std::string> taken;
        root.traverse([&](Object3D& o) {
            if (taken.insert(o.uuid).second) return;
            if (!o.is<Bone>() && !aimedAt.contains(&o) && o.type() != "SplatCloud") return;

            int n = 2;
            std::string id;
            do id = o.uuid + "-" + std::to_string(n++);
            while (!taken.insert(id).second);
            meta.nodeIds.emplace(&o, id);
        });

        if (!meta.nodeIds.empty()) {
            meta.warn(std::to_string(meta.nodeIds.size()) +
                      " node(s) that others refer to share their uuid with another - each is written under a new one");
        }
    }

    json writeObject(Object3D& object, Meta& meta, bool includeMatrix = true);

    json writeShadow(LightShadow& shadow, Meta& meta) {

        json data;
        data["bias"] = shadow.bias;
        data["normalBias"] = shadow.normalBias;
        data["radius"] = shadow.radius;
        data["mapSize"] = toArray(shadow.mapSize);
        if (shadow.intensity != 1) data["intensity"] = shadow.intensity;
        if (!shadow.autoUpdate) data["autoUpdate"] = false;
        if (const auto* spot = dynamic_cast<const SpotLightShadow*>(&shadow); spot && spot->focus != 1) data["focus"] = spot->focus;

        if (shadow.camera) {
            data["camera"] = writeObject(*shadow.camera, meta, false);
        }

        return data;
    }

    json writeObject(Object3D& object, Meta& meta, bool includeMatrix) {

        json data;

        // A linked subtree writes a path and a table of edits where its
        // geometry, materials and children would otherwise go.
        const auto marked = assetSource(object);
        const bool builtin = isBuiltinAsset(marked) && builtinIntact(object);
        const auto asset = builtin || (meta.modelStorage == ModelStorage::Reference && !isBuiltinAsset(marked))
                                   ? marked
                                   : std::filesystem::path{};
        const auto source = utils::pathToUtf8(asset);

        // Inside an archive the reference points at a member of that archive,
        // which writeArchiveAssets has already put there — for the formats that
        // can travel in one. The rest keep the old behaviour.
        std::string archiveEntry;
        if (meta.archive && !asset.empty()) {

            if (const auto it = meta.assetEntries.find(source); it != meta.assetEntries.end()) {
                archiveEntry = it->second;
            }
        }

        const bool linked = builtin || (!asset.empty() && (!meta.archive || !archiveEntry.empty()));

        // A subtree the archive could not carry is written out in full instead —
        // which the binary sections make cheap, and which is what the archive is
        // for — but the caller asked for a reference and did not get one, so say
        // which ones, and why.
        if (!asset.empty() && !linked) {

            meta.warn("'" + (object.name.empty() ? object.uuid : object.name) +
                      "' is linked to '" + source + "' - an archive embeds it instead: " +
                      (travelsInArchive(source)
                               ? "its bytes could not be read"
                               : "only self-contained formats (.glb) can travel inside an archive"));
        }

        data["uuid"] = meta.nodeId(object);
        data["type"] = object.type();
        if (!object.name.empty()) data["name"] = object.name;

        if (object.castShadow) data["castShadow"] = true;
        if (object.receiveShadow) data["receiveShadow"] = true;
        if (!object.visible) data["visible"] = false;
        if (!object.frustumCulled) data["frustumCulled"] = false;
        if (object.renderOrder != 0) data["renderOrder"] = object.renderOrder;

        if (!object.userData.empty()) data["userData"] = writeUserData(object.userData, meta);

        data["layers"] = object.layers.mask();

        if (includeMatrix) {
            if (writeTransform(data, object)) data["matrixAutoUpdate"] = false;
            writeNodeState(data, object);
        }

        // ---- splat cloud
        // A reference to its file plus the point-mode look; no geometry, no
        // material, no children of its own (a sensor mesh a play session hung
        // under it is gone by the time anything saves).
        if (object.type() == "SplatCloud") {
            writeSplatCloud(object, data, meta);
            return data;
        }

        // ---- linked asset
        // Everything past this point describes what the object IS, and for a
        // linked subtree that is the asset file's business - geometry,
        // materials, skeletons, clips and children all come back from the
        // re-import. Only the edits made on top of it are ours to record.
        if (linked) {

            // The mark itself stays out of userData here: threeppAsset.path is
            // the authoritative copy, and it is relative. Leaving the absolute
            // sourceFile string in userData would pin this machine's directory
            // layout into an otherwise portable document — every other machine
            // would re-save it with a spurious diff. ObjectLoader re-stamps the
            // mark from the resolved path on load.
            if (data.contains("userData")) {
                data["userData"].erase(assetSourceKey);
                if (data["userData"].empty()) data.erase("userData");
            }

            json ref;
            // A mark is written as it stands: it names an archive elsewhere on
            // this machine, and making it relative to the document would leave a
            // path that no longer splits into an archive and an entry.
            ref["path"] = builtin                            ? source
                          : !archiveEntry.empty()            ? archiveEntry
                          : source.find(archiveAssetMark) != std::string::npos ? source
                                                             : meta.reference(asset);
            ref["nodes"] = writeAssetOverrides(object, meta, builtin);
            data["threeppAsset"] = ref;

            return data;
        }

        // ---- cameras
        if (auto* camera = dynamic_cast<PerspectiveCamera*>(&object)) {
            data["fov"] = camera->fov;
            data["zoom"] = camera->zoom;
            data["near"] = camera->nearPlane;
            data["far"] = camera->farPlane;
            data["focus"] = camera->focus;
            data["aspect"] = camera->aspect;
            data["filmGauge"] = camera->filmGauge;
            data["filmOffset"] = camera->filmOffset;
        } else if (auto* ortho = dynamic_cast<OrthographicCamera*>(&object)) {
            data["zoom"] = ortho->zoom;
            data["left"] = ortho->left;
            data["right"] = ortho->right;
            data["top"] = ortho->top;
            data["bottom"] = ortho->bottom;
            data["near"] = ortho->nearPlane;
            data["far"] = ortho->farPlane;
        }
        if (auto* camera = dynamic_cast<Camera*>(&object); camera && camera->view && camera->view->enabled) {
            const auto& view = *camera->view;
            data["view"] = json{{"enabled", true},
                                {"fullWidth", view.fullWidth}, {"fullHeight", view.fullHeight},
                                {"offsetX", view.offsetX}, {"offsetY", view.offsetY},
                                {"width", view.width}, {"height", view.height}};
        }

        // ---- lights
        if (auto* light = dynamic_cast<Light*>(&object)) {
            writeColor(data, "color", light->color);
            data["intensity"] = light->intensity;

            if (auto* hemi = dynamic_cast<HemisphereLight*>(light)) {
                writeColor(data, "groundColor", hemi->groundColor);
            }
            if (auto* point = dynamic_cast<PointLight*>(light)) {
                data["distance"] = point->distance;
                data["decay"] = point->decay;
                if (point->radius != 0) data["threeppRadius"] = point->radius;
            }
            if (auto* spot = dynamic_cast<SpotLight*>(light)) {
                data["distance"] = spot->distance;
                data["angle"] = spot->angle;
                data["penumbra"] = spot->penumbra;
                data["decay"] = spot->decay;
                if (spot->radius != 0) data["threeppRadius"] = spot->radius;
            }
            if (auto* rect = dynamic_cast<RectAreaLight*>(light)) {
                data["width"] = rect->width;
                data["height"] = rect->height;
            }
            if (auto* withShadow = dynamic_cast<LightWithShadow*>(light)) {
                if (withShadow->shadow) data["shadow"] = writeShadow(*withShadow->shadow, meta);
            }
            // three.js's key. A target with a parent is a node of a scene graph;
            // the default target and a loose object have none, and a loader has
            // nothing to find them by, so of those the place is written.
            if (const auto* aimed = dynamic_cast<const LightWithTarget*>(light)) {
                const auto& target = aimed->target();
                if (target.parent) {
                    data["target"] = meta.nodeId(target);
                } else {
                    Vector3 at = target.position;
                    if (!target.matrixAutoUpdate) at.setFromMatrixPosition(*target.matrix);
                    if (!at.equals(Vector3())) data["threeppTargetPosition"] = toArray(at);
                }
            }
        }

        // ---- scene
        if (auto* scene = dynamic_cast<Scene*>(&object)) {
            if (!scene->background.empty()) {
                if (scene->background.isColor()) {
                    writeColor(data, "background", scene->background.color());
                } else if (auto tex = scene->background.texture()) {
                    data["background"] = writeTexture(*tex, meta);
                }
            }
            if (scene->environment) {
                data["environment"] = writeTexture(*scene->environment, meta);
            }
            // three.js r186 Scene.toJSON names. Rotations are written only when
            // set, so a document without them stays byte-identical (three.js
            // writes them unconditionally).
            const auto eulerArray = [](const Euler& e) {
                return json::array({static_cast<float>(e.x), static_cast<float>(e.y), static_cast<float>(e.z), rotationOrderNames[static_cast<int>(e.getOrder())]});
            };
            const auto isZero = [](const Euler& e) { return static_cast<float>(e.x) == 0 && static_cast<float>(e.y) == 0 && static_cast<float>(e.z) == 0; };
            if (scene->backgroundBlurriness > 0) data["backgroundBlurriness"] = scene->backgroundBlurriness;
            if (scene->backgroundIntensity != 1) data["backgroundIntensity"] = scene->backgroundIntensity;
            if (!isZero(scene->backgroundRotation)) data["backgroundRotation"] = eulerArray(scene->backgroundRotation);
            if (scene->environmentIntensity != 1) data["environmentIntensity"] = scene->environmentIntensity;
            if (!isZero(scene->environmentRotation)) data["environmentRotation"] = eulerArray(scene->environmentRotation);
            if (scene->fog) {
                json entry;
                if (std::holds_alternative<Fog>(*scene->fog)) {
                    const auto& fog = std::get<Fog>(*scene->fog);
                    entry["type"] = "Fog";
                    writeColor(entry, "color", fog.color);
                    entry["near"] = fog.nearPlane;
                    entry["far"] = fog.farPlane;
                } else {
                    const auto& fog = std::get<FogExp2>(*scene->fog);
                    entry["type"] = "FogExp2";
                    writeColor(entry, "color", fog.color);
                    entry["density"] = fog.density;
                }
                data["fog"] = entry;
            }
            if (const auto& layer = scene->heightFog) {
                data["threeppHeightFog"] = json{{"density", layer->density}, {"baseY", layer->baseY}, {"falloff", layer->falloff}, {"noiseAmount", layer->noiseAmount},
                                                {"topNoise", layer->topNoise}, {"topNoiseScale", layer->topNoiseScale}, {"topNoiseSpeed", layer->topNoiseSpeed}};
            }
            if (const auto& wind = scene->wind; wind.strength != 0 || wind.time != 0 || !wind.toward.equals(SceneWind().toward)) {
                data["threeppWind"] = json{{"toward", toArray(wind.toward)}, {"strength", wind.strength}, {"time", wind.time}};
            }
            if (scene->overrideMaterial) data["threeppOverrideMaterial"] = writeMaterial(*scene->overrideMaterial, meta);
            if (!scene->autoUpdate) data["threeppAutoUpdate"] = false;
        }

        // ---- instancing
        if (auto* instanced = dynamic_cast<InstancedMesh*>(&object)) {
            data["count"] = instanced->count();
            if (auto* m = instanced->instanceMatrix()) data["instanceMatrix"] = writeAttribute(*m);
            if (auto* c = instanced->instanceColor()) data["instanceColor"] = writeAttribute(*c);
            // (fade, complement) per row; (1, 0) is one drawn in full
            if (auto* f = instanced->instanceFade()) {
                const auto& rows = f->array();
                bool faded = false;
                for (std::size_t i = 0; i + 1 < rows.size(); i += 2) faded = faded || rows[i] != 1.f || rows[i + 1] != 0.f;
                if (faded) data["threeppInstanceFade"] = writeAttribute(*f);
            }
            if (const auto& sway = instanced->sway) {
                data["threeppSway"] = json{{"lean", sway->lean}, {"flutter", sway->flutter}, {"flutterHz", sway->flutterHz}, {"pivot", toArray(sway->pivot)}};
            }
        }

        // ---- mesh state
        if (const auto* mesh = dynamic_cast<const Mesh*>(&object)) {
            if (mesh->fade() != 1.f) data["threeppFade"] = mesh->fade();
            if (mesh->fadeComplement()) data["threeppFadeComplement"] = true;
        }
        if (auto* morphed = dynamic_cast<ObjectWithMorphTargetInfluences*>(&object)) {
            const auto& influences = morphed->morphTargetInfluences();
            if (std::any_of(influences.begin(), influences.end(), [](float v) { return v != 0.f; })) {
                data["morphTargetInfluences"] = influences;
            }
        }

        // ---- skinning
        if (auto* skinned = dynamic_cast<SkinnedMesh*>(&object)) {
            data["bindMode"] = skinned->bindMode == SkinnedMesh::BindMode::Detached ? "detached" : "attached";
            data["bindMatrix"] = toArray(skinned->bindMatrix);
            if (skinned->skeleton) {
                data["skeleton"] = writeSkeleton(*skinned->skeleton, meta);
            }
        }

        // ---- LOD
        if (auto* lod = dynamic_cast<LOD*>(&object)) {
            data["autoUpdate"] = lod->autoUpdate;
            json levels = json::array();
            for (const auto& level : lod->getLevels()) {
                if (!level.object) continue;
                levels.push_back(json{{"object", meta.nodeId(*level.object)}, {"distance", level.distance}, {"hysteresis", level.hysteresis}});
            }
            data["levels"] = levels;
        }

        // ---- stand of trees (threepp extension: three.js gets the trees as
        // they were last drawn, which are its children)
        if (auto* stand = dynamic_cast<vegetation::Stand*>(&object); stand && stand->field()) {
            json forms = json::array();
            for (const auto& form : stand->forms()) {
                json entry{{"distance", form.distance}};
                if (form.trunk) entry["trunk"]["geometry"] = writeGeometry(*form.trunk, meta);
                if (form.trunkMaterial) entry["trunk"]["material"] = writeMaterial(*form.trunkMaterial, meta);
                if (form.foliage) entry["foliage"]["geometry"] = writeGeometry(*form.foliage, meta);
                if (form.foliageMaterial) entry["foliage"]["material"] = writeMaterial(*form.foliageMaterial, meta);
                forms.push_back(std::move(entry));
            }
            json places = json::array();
            for (const auto& place : stand->places()) places.push_back(toArray(place));
            data["threeppStand"] = json{{"forms", std::move(forms)}, {"places", std::move(places)}, {"cellSize", stand->cellSize()},
                                        {"middle", toArray(stand->middle())}, {"drawn", meta.nodeId(*stand->field())}};
            if (!stand->colors().empty()) {
                json colors = json::array();
                for (const auto& c : stand->colors()) colors.push_back({c.r, c.g, c.b});
                data["threeppStand"]["colors"] = std::move(colors);
            }
        }

        // ---- sprite pivot (threepp extension; ignored by three.js)
        if (auto* sprite = dynamic_cast<Sprite*>(&object)) {
            data["center"] = toArray(sprite->center);
            if (sprite->screenSpace) data["threeppScreenSpace"] = true;
            if (!sprite->screenAnchor.equals(Vector2(0, 1))) data["threeppScreenAnchor"] = toArray(sprite->screenAnchor);
        }

        // ---- articulation (threepp extension; ignored by three.js)
        // Below the linked-asset return on purpose: a referenced subtree comes
        // back from its own file as a live Robot, and the uuids this block names
        // are regenerated by that re-import, so there they would resolve to
        // nothing.
        if (auto* robot = dynamic_cast<Robot*>(&object)) {
            data["threeppRobot"] = writeArticulation(*robot, meta);
        }

        // ---- geometry / material
        if (object.is<Mesh>() || object.is<Line>() || object.is<Points>()) {
            if (auto geometry = object.geometry()) {
                data["geometry"] = writeGeometry(*geometry, meta);
            }
        }

        if (auto* withMaterials = dynamic_cast<ObjectWithMaterials*>(&object)) {
            const auto& materials = withMaterials->materials();
            if (materials.size() == 1 && materials.front()) {
                data["material"] = writeMaterial(*materials.front(), meta);
            } else if (materials.size() > 1) {
                json arr = json::array();
                // (an empty slot is written: a geometry's groups count them)
                for (const auto& m : materials) {
                    if (m) {
                        arr.push_back(writeMaterial(*m, meta));
                    } else {
                        arr.push_back(nullptr);
                    }
                }
                data["material"] = arr;
            }
        } else if (auto material = object.material()) {
            data["material"] = writeMaterial(*material, meta);
        }

        // ---- animations (uuid references into the top-level array)
        if (!object.animations.empty()) {
            json arr = json::array();
            for (const auto& clip : object.animations) {
                if (clip) arr.push_back(writeAnimation(*clip, meta));
            }
            data["animations"] = arr;
        }

        // ---- children
        if (!object.children.empty()) {
            json arr = json::array();
            for (auto* child : object.children) {
                if (!child) continue;
                if (isUnexportable(*child)) {
                    meta.warn(unexportableReason(*child));
                    continue;
                }
                arr.push_back(writeObject(*child, meta));
            }
            // A parent whose children were all dropped writes no children key
            // at all, rather than an empty array nothing else in the format
            // produces.
            if (!arr.empty()) data["children"] = std::move(arr);
        }

        return data;
    }

    // JSON has neither infinity nor NaN. An infinity is written as a number no
    // float holds, which reads back as one; a NaN as null. Returns how many NaN
    // there were that no entry with a uuid has been named for.
    std::size_t storeNonFinite(json& node, Meta& meta) {

        if (auto* number = node.get_ptr<json::number_float_t*>()) {

            if (std::isnan(*number)) {
                node = nullptr;
                return 1;
            }
            if (std::isinf(*number)) *number = std::copysign(1e39, *number);
            return 0;
        }
        if (!node.is_structured()) return 0;

        std::size_t nans = 0;
        for (auto& child : node) nans += storeNonFinite(child, meta);

        if (nans == 0 || !node.contains("uuid")) return nans;

        const auto name = node.value("name", std::string());
        meta.warn("'" + (name.empty() ? node["uuid"].get<std::string>() : name) + "' holds " + std::to_string(nans) +
                  " NaN - JSON has no number for it, and it is written as null");
        return 0;
    }

}// namespace

const std::vector<std::string>& ObjectExporter::warnings() const {

    return warnings_;
}

std::string ObjectExporter::toJson(Object3D& object, const ObjectExporterOptions& options) {

    return write(object, options, nullptr);
}

std::string ObjectExporter::write(Object3D& object, const ObjectExporterOptions& options, ZipWriter* archive) {

    warnings_.clear();

    Meta meta;
    meta.imageStorage = options.images;
    meta.modelStorage = options.models;
    meta.resourcePath = options.resourcePath;
    meta.archive = archive;

    // Before the walk: the asset entry names are numbered over the whole
    // scene's sources, and writeObject only ever sees one subtree at a time.
    if (archive && options.models == ModelStorage::Reference) writeArchiveAssets(object, meta);

    nameNodes(object, meta);

    json output;
    output["metadata"] = json{
            {"version", 4.5},
            {"type", "Object"},
            {"generator", "threepp.ObjectExporter"}};

    // The root gets the same check its children get, from the other side.
    // Nothing in the editor exports a bare splat cloud — a document is always
    // rooted at a Scene — but this entry point is public, and "write the
    // payload anyway because it happens to be the root" is precisely the
    // outcome isUnexportable exists to prevent. A bare Object3D keeps the
    // identity and the placement, so the caller still gets a document that
    // loads, plus a warning naming what is not in it.
    json objectJson;
    if (isUnexportable(object)) {

        meta.warn(unexportableReason(object));

        objectJson["uuid"] = object.uuid;
        objectJson["type"] = "Object3D";
        if (!object.name.empty()) objectJson["name"] = object.name;
        objectJson["layers"] = object.layers.mask();
        writeTransform(objectJson, object);

    } else {

        objectJson = writeObject(object, meta);
    }

    if (!meta.geometries.empty()) output["geometries"] = meta.geometries;
    if (!meta.materials.empty()) output["materials"] = meta.materials;
    if (!meta.textures.empty()) output["textures"] = meta.textures;
    if (!meta.images.empty()) output["images"] = meta.images;
    if (!meta.skeletons.empty()) output["skeletons"] = meta.skeletons;
    if (!meta.animations.empty()) output["animations"] = meta.animations;

    output["object"] = std::move(objectJson);

    storeNonFinite(output, meta);

    warnings_ = std::move(meta.warnings);

    return options.prettyPrint ? output.dump(2) : output.dump();
}

void ObjectExporter::save(Object3D& object, const std::filesystem::path& path, const ObjectExporterOptions& options) {

    // References are relative to the document, and here we finally know where
    // the document is. An explicitly configured resourcePath still wins.
    auto resolved = options;
    if (resolved.resourcePath.empty()) resolved.resourcePath = path.parent_path();

    auto extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    const bool archive = options.format == DocumentFormat::Archive ||
                         (options.format == DocumentFormat::Auto && extension == ".tpz");

    if (archive) {

        ZipWriter zip;

        // The document is added last though the writer's fixed order puts it
        // first in the file: producing it is what fills the archive with
        // everything the urls in it point at.
        const auto document = write(object, resolved, &zip);
        zip.add(archiveDocument, document);

        zip.writeTo(path);

        return;
    }

    // Built before the target is opened: write() throws on content it cannot
    // encode (a name that is not valid UTF-8 fails in json::dump), and opening
    // the target first would already have truncated the previous save to zero
    // bytes. Written to a temp file and renamed over the target, as
    // ZipWriter::writeTo does, so a short write leaves the old file whole too.
    const auto document = write(object, resolved, nullptr);

    auto temp = path;
    temp += ".tmp";

    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("[ObjectExporter] unable to open file for writing: " + temp.string());
        }

        out.write(document.data(), static_cast<std::streamsize>(document.size()));
        out.flush();

        if (!out) {

            out.close();
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            throw std::runtime_error("[ObjectExporter] short write to: " + temp.string());
        }
    }

    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {

        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        throw std::runtime_error("[ObjectExporter] cannot rename '" + temp.string() + "' onto '" +
                                 path.string() + "': " + ec.message());
    }
}
