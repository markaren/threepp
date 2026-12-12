// GLTFParser: images, textures and materials. See GLTFParser.hpp.

#include "GLTFParser.hpp"

#include "threepp/utils/ThreadPool.hpp"

namespace threepp::gltf {

    namespace {

        // The textures loadMaterial asks for. One missing here is only decoded when asked for, not ahead.
        void collectMaterialTextures(const json& matDef, std::set<int>& textures) {
            const auto object = [](const json& parent, const char* key) -> const json* {
                const auto it = parent.find(key);
                return it != parent.end() && it->is_object() ? &*it : nullptr;
            };
            const auto add = [&](const json* parent, const char* key) {
                if (!parent) return;
                if (const json* info = object(*parent, key)) {
                    const auto index = info->find("index");
                    if (index != info->end() && index->is_number_integer()) textures.insert(index->get<int>());
                }
            };
            const json* ext = object(matDef, "extensions");
            const json* pbr = object(matDef, "pbrMetallicRoughness");
            add(pbr, "baseColorTexture");
            if (ext && ext->contains("KHR_materials_unlit")) return;
            add(pbr, "metallicRoughnessTexture");
            add(&matDef, "normalTexture");
            add(&matDef, "occlusionTexture");
            add(&matDef, "emissiveTexture");
            if (!ext) return;
            add(object(*ext, "KHR_materials_transmission"), "transmissionTexture");
            const json* clearcoat = object(*ext, "KHR_materials_clearcoat");
            add(clearcoat, "clearcoatTexture");
            add(clearcoat, "clearcoatRoughnessTexture");
            add(clearcoat, "clearcoatNormalTexture");
        }

    }// namespace

    int GLTFParser::textureImageSource(const json& texDef, bool& dds) {
        int imageIdx = texDef.value("source", -1);
        // EXT_texture_webp keeps the WebP image's index INSIDE the
        // extension. The top-level `source` beside it is the PNG/JPEG
        // fallback for readers that cannot decode WebP, and an asset that
        // lists the extension as REQUIRED leaves it out altogether
        // (Khronos sample SheenWoodLeatherSofa: all 13 textures). Read
        // only from the top level, such a texture had no image at all, and
        // the model came up untextured on every backend without a word.
        // ImageLoader has decoded WebP since the splat work (it sniffs the
        // RIFF/WEBP magic, so the bytes need no other help from here), so
        // the extension's image is the one to prefer, as the spec asks of
        // a reader that supports it.
        if (const auto ext = texDef.find("extensions"); ext != texDef.end()) {
            if (const auto webp = ext->find("EXT_texture_webp");
                webp != ext->end() && webp->contains("source")) {
                imageIdx = (*webp)["source"].get<int>();
            }
        }
        // MSFT_texture_dds: a block-compressed DDS image, its mip chain
        // included, which stays compressed on the way to the GPU.
        // scripts/fbx_to_gltf.py writes it for assets that ship DDS maps
        // (the Amazon Bistro), so they need no PNG re-encode.
        dds = false;
        if (const auto ext = texDef.find("extensions"); ext != texDef.end()) {
            if (const auto msft = ext->find("MSFT_texture_dds");
                msft != ext->end() && msft->contains("source")) {
                imageIdx = (*msft)["source"].get<int>();
                dds = true;
            }
        }
        return imageIdx;
    }

    void GLTFParser::prefetchImages() {
        // the materials the primitives name, their variants' included
        std::set<int> materials;
        const auto addMaterial = [&materials](const json& def) {
            const auto m = def.find("material");
            if (m != def.end() && m->is_number_integer()) materials.insert(m->get<int>());
        };
        if (const auto meshes = gltf.find("meshes"); meshes != gltf.end() && meshes->is_array()) {
            for (const auto& mesh : *meshes) {
                const auto prims = mesh.find("primitives");
                if (prims == mesh.end() || !prims->is_array()) continue;
                for (const auto& prim : *prims) {
                    addMaterial(prim);
                    const auto ext = prim.find("extensions");
                    if (ext == prim.end()) continue;
                    const auto variants = ext->find("KHR_materials_variants");
                    if (variants == ext->end()) continue;
                    const auto mappings = variants->find("mappings");
                    if (mappings == variants->end() || !mappings->is_array()) continue;
                    for (const auto& mapping : *mappings) addMaterial(mapping);
                }
            }
        }

        std::set<int> textures;
        for (const int i : materials) {
            if (const json* material = element(gltf, "materials", i)) collectMaterialTextures(*material, textures);
        }

        std::set<int> images;
        for (const int i : textures) {
            const json* texture = element(gltf, "textures", i);
            if (!texture || !texture->is_object()) continue;
            try {
                bool dds = false;
                const int image = textureImageSource(*texture, dds);
                // a DDS is not decoded, only read
                if (!dds && element(gltf, "images", image)) images.insert(image);
            } catch (const std::exception&) {
                // loadTexture meets it again and reports it
            }
        }
        if (images.size() < 2) return;// a pool decodes one image no sooner

        // The bytes are fetched here, on one thread: a bufferView may bring its buffer in.
        struct Job {
            int index;
            std::vector<uint8_t> raw;
            bool isEmbedded = true;
            std::optional<Image> image;
        };
        std::vector<Job> jobs;
        jobs.reserve(images.size());
        for (const int i : images) {
            try {
                const json& def = *element(gltf, "images", i);
                const auto uri = def.find("uri");
                if (!def.contains("bufferView") && uri != def.end() && uri->is_string()) {
                    const auto path = uri->get<std::string>();
                    // a file that is not there is left to loadImageBytes' own warning
                    std::error_code ec;
                    if (path.rfind("data:", 0) != 0 && !fs::is_regular_file(basePath / percentDecode(path), ec)) continue;
                }
                Job job{i};
                job.raw = loadImageBytes(i, job.isEmbedded);
                if (!job.raw.empty()) jobs.push_back(std::move(job));
            } catch (const std::exception&) {
                // thrown again by the load that asks for the image
            }
        }

        ThreadPool::shared().parallelFor(
                0, static_cast<int>(jobs.size()), [&jobs](int i) {
                    // nothing may leave a pool thread: a failed decode is tried again when asked for
                    try {
                        jobs[i].image = ImageLoader().load(jobs[i].raw, 4, false);
                    } catch (...) {
                    }
                },
                1);

        for (auto& job : jobs) {
            if (job.image) {
                prefetchedImages.emplace(job.index, PrefetchedImage{std::move(job.raw), job.isEmbedded, std::move(*job.image)});
            }
        }
    }

    // The encoded bytes of an image, from a bufferView, a data: uri or a
    // file beside the document. `isEmbedded` says which: false only for
    // the file. A file that cannot be opened gives no bytes, and a warning
    // that names it: the model loses that texture, not everything else.
    std::vector<uint8_t> GLTFParser::loadImageBytes(int imageIdx, bool& isEmbedded) {
        isEmbedded = true;
        const json* image = element(gltf, "images", imageIdx);
        if (!image) {
            THREEPP_LOG(kLog, Warn) << "Image " << imageIdx << " does not exist: its texture loads without an image";
            return {};
        }
        const auto& imgDef = *image;
        std::vector<uint8_t> raw;

        if (imgDef.contains("bufferView")) {
            // Range-checked against the buffer: an image's byteLength is as
            // much the document's word as an accessor's count.
            const ViewBytes view = bufferViewBytes(imgDef["bufferView"].get<int>());
            raw.assign(view.ptr, view.ptr + view.size);
        } else if (imgDef.contains("uri")) {
            std::string uri = imgDef["uri"].get<std::string>();
            if (uri.rfind("data:", 0) == 0) {
                auto bytes = utils::decodeDataUri(uri);
                if (!bytes) throw std::runtime_error("Image " + std::to_string(imageIdx) + " has a data: URI without a payload");
                raw = std::move(*bytes);
            } else {
                fs::path p = basePath / utils::pathFromUtf8(percentDecode(uri));
                std::ifstream f(p, std::ios::binary);
                if (!f) {
                    THREEPP_LOG(kLog, Warn) << "Cannot open image " << p.string() << ": its texture loads without an image";
                    return {};
                }
                raw = readAllBytes(f, p);
                isEmbedded = false;
            }
        } else {
            throw std::runtime_error("Image " + std::to_string(imageIdx) + " has no source");
        }
        return raw;
    }

    // `embedded`, when given, receives the encoded bytes for an image
    // the .glb carries INSIDE itself (a bufferView, or a data: uri) —
    // the ones with no file anywhere for an exporter to point at. An
    // image referenced by path keeps having a file, so it gets nothing
    // and the caller stays on the path it always had.
    std::optional<Image> GLTFParser::loadImageData(int imageIdx, std::vector<uint8_t>* embedded) {
        if (auto ahead = prefetchedImages.extract(imageIdx); !ahead.empty()) {
            auto& prefetched = ahead.mapped();
            if (embedded && prefetched.isEmbedded) *embedded = std::move(prefetched.raw);
            return std::move(prefetched.image);
        }

        bool isEmbedded = true;
        auto raw = loadImageBytes(imageIdx, isEmbedded);
        if (raw.empty()) return std::nullopt;

        ImageLoader loader;
        // flipY false: glTF's UV origin is the top-left corner, so the
        // rows are used in the order the file stores them. Whatever
        // reads the retained bytes back has to agree.
        auto image = loader.load(raw, 4, false);
        if (image && embedded && isEmbedded) *embedded = std::move(raw);

        return image;
    }

    std::shared_ptr<Texture> GLTFParser::loadTexture(int texIdx, ColorSpace cs) {
        const std::pair<int, int> key{texIdx, static_cast<int>(cs)};
        if (auto it = textureCache.find(key); it != textureCache.end())
            return it->second;

        const json* texture = element(gltf, "textures", texIdx);
        if (!texture) {
            THREEPP_LOG(kLog, Warn) << "Texture " << texIdx << " does not exist: a material loads without it";
            return nullptr;
        }
        const auto& texDef = *texture;
        bool dds = false;
        const int imageIdx = textureImageSource(texDef, dds);
        if (imageIdx < 0) return nullptr;

        std::shared_ptr<Texture> tex;
        if (dds) {
            bool isEmbedded = true;
            const auto raw = loadImageBytes(imageIdx, isEmbedded);
            if (raw.empty()) return nullptr;
            // flipY false, as for every glTF image: rows stay in the
            // top-down order the DDS stores them.
            tex = DDSLoader().loadFromMemory(raw, false);
            if (!tex) return nullptr;
            tex->colorSpace = cs;
        } else if (const auto made = imageTextures.find(imageIdx); made != imageTextures.end()) {
            // One image, another texture of it (its own sampler, or colour space): copying the pixels
            // costs a small part of decoding them again.
            tex = Texture::create(std::vector<Image>(1, made->second->image()));
            tex->colorSpace = cs;
            tex->flipY = false;
            tex->encodedSource = made->second->encodedSource;
            tex->needsUpdate();
        } else {
            std::vector<uint8_t> encoded;
            auto image = loadImageData(imageIdx, &encoded);
            if (!image) return nullptr;

            // Move the decoded pixels straight into the texture: no copy and
            // no lingering decode buffer. (A braced list would copy them.)
            std::vector<Image> pixels;
            pixels.push_back(std::move(*image));
            tex = Texture::create(std::move(pixels));
            tex->colorSpace = cs;
            tex->flipY = false;// decoded top-down above
            // The bytes this came in as, for a texture the .glb keeps inside
            // itself and that therefore has no sourceFile. Carries the same
            // flipY the decode above used (see Texture::encodedSource).
            tex->encodedSource = Texture::EncodedImage::from(std::move(encoded), false);
            tex->needsUpdate();
            imageTextures.emplace(imageIdx, tex);
        }

        // glTF 2.0 §3.8.4: when sampler is undefined, repeat wrapping
        // and auto filtering must be used. Texture's C++ default is
        // ClampToEdge, so always default to Repeat for glTF assets.
        tex->wrapS = TextureWrapping::Repeat;
        tex->wrapT = TextureWrapping::Repeat;

        // Apply sampler settings if present
        const json* sampler = nullptr;
        if (texDef.contains("sampler")) {
            const int samplerIdx = texDef["sampler"].get<int>();
            sampler = element(gltf, "samplers", samplerIdx);
            if (!sampler) {
                THREEPP_LOG(kLog, Warn) << "Sampler " << samplerIdx << " of texture " << texIdx
                                        << " does not exist: the texture repeats and filters by default";
            }
        }
        if (sampler) {
            const auto& samp = *sampler;
            int wrapS = samp.value("wrapS", WRAP_REPEAT);
            int wrapT = samp.value("wrapT", WRAP_REPEAT);
            auto toWrap = [](int w) -> TextureWrapping {
                if (w == WRAP_CLAMP_TO_EDGE) return TextureWrapping::ClampToEdge;
                if (w == WRAP_MIRRORED_REPEAT) return TextureWrapping::MirroredRepeat;
                return TextureWrapping::Repeat;
            };
            tex->wrapS = toWrap(wrapS);
            tex->wrapT = toWrap(wrapT);

            // Filters: only override threepp's defaults (magFilter=Linear,
            // minFilter=LinearMipmapLinear, generateMipmaps=true) when the
            // sampler explicitly specifies one — an unspecified filter is
            // glTF "auto", which those defaults already match.
            if (samp.contains("magFilter")) {
                tex->magFilter = samp["magFilter"].get<int>() == FILTER_NEAREST
                                         ? Filter::Nearest
                                         : Filter::Linear;
            }
            if (samp.contains("minFilter")) {
                switch (samp["minFilter"].get<int>()) {
                    case FILTER_NEAREST:                tex->minFilter = Filter::Nearest; break;
                    case FILTER_LINEAR:                 tex->minFilter = Filter::Linear; break;
                    case FILTER_NEAREST_MIPMAP_NEAREST: tex->minFilter = Filter::NearestMipmapNearest; break;
                    case FILTER_LINEAR_MIPMAP_NEAREST:  tex->minFilter = Filter::LinearMipmapNearest; break;
                    case FILTER_NEAREST_MIPMAP_LINEAR:  tex->minFilter = Filter::NearestMipmapLinear; break;
                    case FILTER_LINEAR_MIPMAP_LINEAR:   tex->minFilter = Filter::LinearMipmapLinear; break;
                    default: break;
                }
                // A non-mipmap min filter samples only the base level, so
                // mipmap generation is pointless (and the GL renderer keys
                // its glGenerateMipmap on this flag).
                // A DDS brings its own mips, and compressed blocks cannot
                // be filtered into new ones.
                const int mf = samp["minFilter"].get<int>();
                tex->generateMipmaps =
                        !dds && (mf != FILTER_NEAREST && mf != FILTER_LINEAR);
            }
        }

        textureCache[key] = tex;
        return tex;
    }

    // Load a texture and apply KHR_texture_transform (+ non-zero
    // texCoord) from a textureInfo JSON node. When no transform is
    // present and texCoord == 0 the shared base texture is returned
    // unchanged (no clone). Otherwise a transformed clone is produced
    // and cached by (texIdx, colorSpace, offset/scale/rotation/texCoord),
    // so identical transforms clone at most once instead of per slot.
    std::shared_ptr<Texture> GLTFParser::applyTextureTransform(
            const json& texInfo, int texIdx, ColorSpace cs) {
        auto tex = loadTexture(texIdx, cs);
        if (!tex) return tex;
        int texCoordVal = texInfo.value("texCoord", 0);
        bool hasTransform = false;
        float offX = 0, offY = 0, scX = 1, scY = 1, rot = 0;
        if (texInfo.contains("extensions") &&
            texInfo["extensions"].contains("KHR_texture_transform")) {
            hasTransform = true;
            const auto& tt = texInfo["extensions"]["KHR_texture_transform"];
            // Two numbers each; a shorter array is ignored rather than read past.
            if (tt.contains("offset")) {
                if (const auto& offset = tt["offset"]; offset.is_array() && offset.size() >= 2) {
                    offX = offset[0].get<float>();
                    offY = offset[1].get<float>();
                } else {
                    THREEPP_LOG(kLog, Warn) << "A KHR_texture_transform offset of texture " << texIdx
                                            << " is not two numbers and is ignored";
                }
            }
            if (tt.contains("scale")) {
                if (const auto& scale = tt["scale"]; scale.is_array() && scale.size() >= 2) {
                    scX = scale[0].get<float>();
                    scY = scale[1].get<float>();
                } else {
                    THREEPP_LOG(kLog, Warn) << "A KHR_texture_transform scale of texture " << texIdx
                                            << " is not two numbers and is ignored";
                }
            }
            rot = tt.value("rotation", 0.0f);
            texCoordVal = tt.value("texCoord", texCoordVal);
        }
        if (!hasTransform && texCoordVal == 0) return tex;

        const std::tuple<int, int, float, float, float, float, float, int> key{
                texIdx, static_cast<int>(cs), offX, offY, scX, scY, rot, texCoordVal};
        if (auto it = textureTransformCache.find(key); it != textureTransformCache.end())
            return it->second;

        // Clone to avoid sharing transforms between channels
        auto clone = tex->clone();
        clone->offset = {offX, offY};
        clone->repeat = {scX, scY};
        clone->rotation = rot;
        clone->center = {0, 0};
        clone->channel = texCoordVal;
        clone->updateMatrix();
        textureTransformCache[key] = clone;
        return clone;
    }

    void GLTFParser::reportUnhandledMaterialExtensions() const {
        if (!gltf.contains("materials") || !gltf["materials"].is_array()) return;
        // Keep in step with loadMaterial: every extension name it reads, and with the
        // list of supported extensions in requireSupportedExtensions (GLTFLoader.cpp).
        static const std::set<std::string> handled{
                "KHR_materials_unlit",
                "KHR_materials_transmission",
                "KHR_materials_clearcoat",
                "KHR_materials_ior",
                "KHR_materials_dispersion",
                "KHR_materials_specular",
                "KHR_materials_sheen",
                "KHR_materials_volume",
                "KHR_materials_iridescence",
                "KHR_materials_emissive_strength",
                "KHR_texture_transform",
        };
        std::set<std::string> unhandled;
        for (const auto& matDef : gltf["materials"]) {
            if (!matDef.is_object() || !matDef.contains("extensions") || !matDef["extensions"].is_object()) continue;
            for (const auto& [name, _] : matDef["extensions"].items()) {
                if (!handled.count(name)) unhandled.insert(name);
            }
        }
        if (unhandled.empty()) return;
        std::string list;
        for (const auto& name : unhandled) {
            if (!list.empty()) list += ", ";
            list += name;
        }
        THREEPP_LOG(kLog, Warn) << "Material extensions not supported, loaded as if absent: " << list;
    }

    std::shared_ptr<Material> GLTFParser::loadMaterial(int matIdx) {
        auto it = materialCache.find(matIdx);
        if (it != materialCache.end()) return it->second;

        const json* material = element(gltf, "materials", matIdx);
        if (!material) {
            THREEPP_LOG(kLog, Warn) << "Material " << matIdx << " does not exist and is ignored";
            materialCache[matIdx] = nullptr;// one warning per index
            return nullptr;
        }
        const auto& matDef = *material;

        // KHR_materials_unlit → MeshBasicMaterial
        if (matDef.contains("extensions") &&
            matDef["extensions"].contains("KHR_materials_unlit")) {
            auto basicMat = MeshBasicMaterial::create();
            basicMat->name = matDef.value("name", "");
            if (matDef.contains("pbrMetallicRoughness")) {
                const auto& pbr = matDef["pbrMetallicRoughness"];
                if (pbr.contains("baseColorFactor")) {
                    auto f = pbr["baseColorFactor"].get<std::vector<float>>();
                    if (f.size() >= 3) {
                        basicMat->color = Color(f[0], f[1], f[2]);
                        if (f.size() > 3) basicMat->opacity = f[3];
                    } else {
                        THREEPP_LOG(kLog, Warn) << "The baseColorFactor of material " << matIdx
                                                << " has fewer than 3 numbers and is ignored";
                    }
                }
                if (pbr.contains("baseColorTexture")) {
                    int ti = pbr["baseColorTexture"]["index"].get<int>();
                    basicMat->map = applyTextureTransform(pbr["baseColorTexture"], ti);
                }
            }
            std::string alphaMode = matDef.value("alphaMode", "OPAQUE");
            if (alphaMode == "BLEND") {
                basicMat->transparent = true;
            } else if (alphaMode == "MASK") {
                basicMat->alphaTest = matDef.value("alphaCutoff", 0.5f);
            }
            if (matDef.value("doubleSided", false)) {
                basicMat->side = Side::Double;
            }
            materialCache[matIdx] = basicMat;
            return basicMat;
        }

        // Check if we need MeshPhysicalMaterial (for transmission, clearcoat, etc.)
        bool needsPhysical = false;
        if (matDef.contains("extensions")) {
            const auto& ext = matDef["extensions"];
            if (ext.contains("KHR_materials_transmission") ||
                ext.contains("KHR_materials_clearcoat") ||
                ext.contains("KHR_materials_ior") ||
                ext.contains("KHR_materials_dispersion") ||
                ext.contains("KHR_materials_specular") ||
                ext.contains("KHR_materials_sheen") ||
                ext.contains("KHR_materials_volume") ||
                ext.contains("KHR_materials_iridescence")) {
                needsPhysical = true;
            }
        }

        std::shared_ptr<MeshStandardMaterial> mat;
        std::shared_ptr<MeshPhysicalMaterial> physMat;
        if (needsPhysical) {
            physMat = MeshPhysicalMaterial::create();
            mat = physMat;
        } else {
            mat = MeshStandardMaterial::create();
        }
        mat->name = matDef.value("name", "");

        // PBR Metallic-Roughness
        if (matDef.contains("pbrMetallicRoughness")) {
            const auto& pbr = matDef["pbrMetallicRoughness"];

            // Base color factor
            if (pbr.contains("baseColorFactor")) {
                auto f = pbr["baseColorFactor"].get<std::vector<float>>();
                if (f.size() >= 3) {
                    mat->color = Color(f[0], f[1], f[2]);
                    if (f.size() > 3) mat->opacity = f[3];
                } else {
                    THREEPP_LOG(kLog, Warn) << "The baseColorFactor of material " << matIdx
                                            << " has fewer than 3 numbers and is ignored";
                }
            }

            // Base color texture
            if (pbr.contains("baseColorTexture")) {
                int ti = pbr["baseColorTexture"]["index"].get<int>();
                mat->map = applyTextureTransform(pbr["baseColorTexture"], ti);
            }

            // Metalness / roughness
            mat->metalness = pbr.value("metallicFactor", 1.0f);
            mat->roughness = pbr.value("roughnessFactor", 1.0f);

            // Metallic-roughness texture (G=roughness, B=metalness per spec)
            if (pbr.contains("metallicRoughnessTexture")) {
                int ti = pbr["metallicRoughnessTexture"]["index"].get<int>();
                auto tex = applyTextureTransform(pbr["metallicRoughnessTexture"], ti, ColorSpace::Linear);
                mat->metalnessMap = tex;
                mat->roughnessMap = tex;
            }
        }

        // Normal map
        if (matDef.contains("normalTexture")) {
            int ti = matDef["normalTexture"]["index"].get<int>();
            mat->normalMap = applyTextureTransform(matDef["normalTexture"], ti, ColorSpace::Linear);
            float scale = matDef["normalTexture"].value("scale", 1.0f);
            mat->normalScale = Vector2{scale, scale};
        }

        // Occlusion map
        if (matDef.contains("occlusionTexture")) {
            int ti = matDef["occlusionTexture"]["index"].get<int>();
            mat->aoMap = applyTextureTransform(matDef["occlusionTexture"], ti, ColorSpace::Linear);
            mat->aoMapIntensity = matDef["occlusionTexture"].value("strength", 1.0f);
        }

        // Emissive
        if (matDef.contains("emissiveFactor")) {
            auto e = matDef["emissiveFactor"].get<std::vector<float>>();
            if (e.size() >= 3) {
                mat->emissive = Color(e[0], e[1], e[2]);
            } else {
                THREEPP_LOG(kLog, Warn) << "The emissiveFactor of material " << matIdx
                                        << " has fewer than 3 numbers and is ignored";
            }
        }
        if (matDef.contains("emissiveTexture")) {
            int ti = matDef["emissiveTexture"]["index"].get<int>();
            mat->emissiveMap = applyTextureTransform(matDef["emissiveTexture"], ti);
        }

        // Alpha mode
        std::string alphaMode = matDef.value("alphaMode", "OPAQUE");
        if (alphaMode == "BLEND") {
            mat->transparent = true;
        } else if (alphaMode == "MASK") {
            mat->alphaTest = matDef.value("alphaCutoff", 0.5f);
        }

        // Double-sided
        if (matDef.value("doubleSided", false)) {
            mat->side = Side::Double;
        }

        // KHR_materials_emissive_strength applies to every material, not only
        // the physical ones (needsPhysical does not ask for it): a plain
        // material with this extension otherwise loaded at intensity 1.
        if (matDef.contains("extensions") &&
            matDef["extensions"].contains("KHR_materials_emissive_strength")) {
            mat->emissiveIntensity =
                    matDef["extensions"]["KHR_materials_emissive_strength"].value("emissiveStrength", 1.0f);
        }

        // Extensions (MeshPhysicalMaterial properties)
        if (physMat && matDef.contains("extensions")) {
            const auto& ext = matDef["extensions"];

            // KHR_materials_transmission
            if (ext.contains("KHR_materials_transmission")) {
                const auto& tr = ext["KHR_materials_transmission"];
                physMat->transmission = tr.value("transmissionFactor", 0.0f);
                if (tr.contains("transmissionTexture")) {
                    int ti = tr["transmissionTexture"]["index"].get<int>();
                    physMat->transmissionMap = loadTexture(ti, ColorSpace::Linear);
                }
                // glTF: transmission WITHOUT KHR_materials_volume is a THIN-WALLED
                // surface (a watch crystal, a car window). thickness stays 0, which
                // is what thin-walled means to the renderers; the volume block
                // below gives a closed solid its thicknessFactor.
            }

            // KHR_materials_ior
            if (ext.contains("KHR_materials_ior")) {
                const auto& iorExt = ext["KHR_materials_ior"];
                physMat->setIor(iorExt.value("ior", 1.5f));
            }

            // KHR_materials_dispersion
            if (ext.contains("KHR_materials_dispersion")) {
                const auto& dispExt = ext["KHR_materials_dispersion"];
                physMat->dispersion = dispExt.value("dispersion", 0.0f);
            }

            // KHR_materials_sheen
            if (ext.contains("KHR_materials_sheen")) {
                const auto& sh = ext["KHR_materials_sheen"];
                if (sh.contains("sheenColorFactor")) {
                    auto c = sh["sheenColorFactor"];
                    physMat->sheenColor = Color(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
                }
                physMat->sheenRoughness = sh.value("sheenRoughnessFactor", 0.0f);
            }

            // KHR_materials_specular
            if (ext.contains("KHR_materials_specular")) {
                const auto& sp = ext["KHR_materials_specular"];
                physMat->specularIntensity = sp.value("specularFactor", 1.0f);
                if (sp.contains("specularColorFactor")) {
                    auto c = sp["specularColorFactor"];
                    physMat->specularColor = Color(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
                }
            }

            // KHR_materials_volume
            if (ext.contains("KHR_materials_volume")) {
                const auto& vol = ext["KHR_materials_volume"];
                physMat->attenuationDistance = vol.value("attenuationDistance", 0.0f);
                if (vol.contains("attenuationColor")) {
                    auto c = vol["attenuationColor"];
                    physMat->attenuationColor = Color(c[0].get<float>(), c[1].get<float>(), c[2].get<float>());
                }
                // > 0: the mesh bounds a volume (refracted in and out); 0 keeps it
                // thin-walled, as the extension defines.
                physMat->thickness = vol.value("thicknessFactor", 0.0f);
            }

            // KHR_materials_clearcoat
            if (ext.contains("KHR_materials_clearcoat")) {
                const auto& cc = ext["KHR_materials_clearcoat"];
                physMat->clearcoat = cc.value("clearcoatFactor", 0.0f);
                if (cc.contains("clearcoatTexture")) {
                    int ti = cc["clearcoatTexture"]["index"].get<int>();
                    physMat->clearcoatMap = loadTexture(ti, ColorSpace::Linear);
                }
                physMat->clearcoatRoughness = cc.value("clearcoatRoughnessFactor", 0.0f);
                if (cc.contains("clearcoatRoughnessTexture")) {
                    int ti = cc["clearcoatRoughnessTexture"]["index"].get<int>();
                    physMat->clearcoatRoughnessMap = loadTexture(ti, ColorSpace::Linear);
                }
                if (cc.contains("clearcoatNormalTexture")) {
                    int ti = cc["clearcoatNormalTexture"]["index"].get<int>();
                    physMat->clearcoatNormalMap = loadTexture(ti, ColorSpace::Linear);
                    float scale = cc["clearcoatNormalTexture"].value("scale", 1.0f);
                    physMat->clearcoatNormalScale = Vector2{scale, scale};
                }
            }

            // KHR_materials_iridescence
            if (ext.contains("KHR_materials_iridescence")) {
                const auto& ir = ext["KHR_materials_iridescence"];
                physMat->iridescence = ir.value("iridescenceFactor", 0.0f);
                physMat->iridescenceIOR = ir.value("iridescenceIor", 1.3f);
                // Spec: thicknessMaximum is used as the constant thickness
                // when no thickness texture is present (which we don't sample yet).
                physMat->iridescenceThicknessNm = ir.value("iridescenceThicknessMaximum", 400.0f);
            }
        }

        // Hair cards (MaterialWithHair): the material's extras {"threepp_hair": 0..1}, which Blender's
        // glTF exporter writes from a custom property of that name on the material (export extras on).
        if (const auto ex = matDef.find("extras"); ex != matDef.end() && ex->is_object()) {
            if (const auto h = ex->find("threepp_hair"); h != ex->end() && h->is_number()) {
                mat->hair = std::clamp(h->get<float>(), 0.f, 1.f);
            }
            // Skin (MaterialWithSkin): {"threepp_skin": 0..1, "threepp_skin_scatter": x}, the same way.
            if (const auto sk = ex->find("threepp_skin"); sk != ex->end() && sk->is_number()) {
                mat->skin = std::clamp(sk->get<float>(), 0.f, 1.f);
            }
            if (const auto sc = ex->find("threepp_skin_scatter"); sc != ex->end() && sc->is_number()) {
                mat->skinScatter = std::clamp(sc->get<float>(), 0.1f, 10.f);
            }
        }

        materialCache[matIdx] = mat;
        return mat;
    }

}// namespace threepp::gltf
