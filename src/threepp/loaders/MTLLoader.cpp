
#include "threepp/loaders/MTLLoader.hpp"

#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/materials/MeshPhongMaterial.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <system_error>
#include <functional>
#include <utility>

namespace {
    constinit threepp::log::Category kLog{"loader.obj"};
}

using namespace threepp;

namespace {

    // The whole token is a number. No exception, whatever the token is, and no
    // locale: a '.' is the decimal point wherever the program runs.
    bool parseNumber(const std::string& token, float& number) {

        const char* first = token.data();
        const char* const last = first + token.size();
        if (first != last && *first == '+') ++first;// from_chars takes no plus sign
        if (first == last) return false;

#if defined(__cpp_lib_to_chars)
        const auto [end, error] = std::from_chars(first, last, number);
        return error == std::errc() && end == last;
#else
        // libc++ without float from_chars (see ColladaLoader.cpp): strtof stops at
        // the token's terminating null. It reads the C locale's decimal point.
        char* end = nullptr;
        number = std::strtof(first, &end);
        return end == last;
#endif
    }

    // The value of a Ka, Kd, Ks or Ke statement: `r g b`, or `r` alone, which the
    // format defines as r r r. Empty for anything else, such as the `spectral` and
    // `xyz` forms, which name a file or a colour space instead of three numbers.
    std::vector<float> parseColor(const std::string& value) {

        std::vector<float> numbers;
        for (const auto& token : utils::split(value, ' ')) {
            if (token.empty()) continue;

            float number;
            if (!parseNumber(token, number)) return {};
            numbers.push_back(number);
        }

        if (numbers.size() == 1) return {numbers[0], numbers[0], numbers[0]};
        if (numbers.size() < 3) return {};

        numbers.resize(3);
        return numbers;
    }

    struct TexParams {
        Vector2 scale;
        Vector2 offset;
        std::string url;
    };

    bool getMapForType(const MeshPhongMaterial& mat, const std::string& mapType) {

        if (mapType == "map") {
            return mat.map != nullptr;
        } else if (mapType == "specularMap") {
            return mat.specularMap != nullptr;
        } else if (mapType == "emissiveMap") {
            return mat.emissiveMap != nullptr;
        } else if (mapType == "normalMap") {
            return mat.normalMap != nullptr;
        } else if (mapType == "bumpMap") {
            return mat.bumpMap != nullptr;
        } else if (mapType == "alphaMap") {
            return mat.alphaMap != nullptr;
        } else {
            throw std::runtime_error("Illegal map type: " + mapType);
        }
    }

    void setMapForType(MeshPhongMaterial& mat, const std::string& mapType, std::shared_ptr<Texture> map) {

        if (mapType == "map") {
            mat.map = std::move(map);
        } else if (mapType == "specularMap") {
            mat.specularMap = std::move(map);
        } else if (mapType == "emissiveMap") {
            mat.emissiveMap = std::move(map);
        } else if (mapType == "normalMap") {
            mat.normalMap = std::move(map);
        } else if (mapType == "bumpMap") {
            mat.bumpMap = std::move(map);
        } else if (mapType == "alphaMap") {
            mat.alphaMap = std::move(map);
        } else {
            throw std::runtime_error("Illegal map type: " + mapType);
        }
    }

    // Removes `option` and the numbers that follow it from `items`, and returns
    // them: at most `most`, and at least none, because the format makes v and w of
    // `-s u v w` optional. The last item is the file name and is never taken.
    std::vector<float> takeOption(std::vector<std::string>& items, const std::string& option, size_t most) {

        const auto found = std::ranges::find(items, option);
        if (found == items.end()) return {};

        const auto first = static_cast<size_t>(found - items.begin());
        size_t next = first + 1;
        std::vector<float> numbers;
        while (numbers.size() < most && next + 1 < items.size()) {

            float number;
            if (items[next].empty()) {// a run of spaces
                ++next;
            } else if (parseNumber(items[next], number)) {
                numbers.push_back(number);
                ++next;
            } else {
                break;
            }
        }

        items.erase(items.begin() + static_cast<std::ptrdiff_t>(first), items.begin() + static_cast<std::ptrdiff_t>(next));
        return numbers;
    }

    TexParams getTextureParams(const std::string& value, MeshPhongMaterial& params) {
        TexParams texParams{.scale = Vector2(1, 1), .offset = Vector2(0, 0), .url = {}};

        auto items = utils::split(value, ' ');

        if (const auto bump = takeOption(items, "-bm", 1); !bump.empty()) {

            params.bumpScale = bump[0];
        }

        if (const auto scale = takeOption(items, "-s", 3); !scale.empty()) {

            texParams.scale.set(scale[0], scale.size() > 1 ? scale[1] : 1.f);
        }

        if (const auto offset = takeOption(items, "-o", 3); !offset.empty()) {

            texParams.offset.set(offset[0], offset.size() > 1 ? offset[1] : 0.f);
        }

        texParams.url = utils::trim(utils::join(items, ' '));
        return texParams;
    }

}// namespace

std::shared_ptr<MaterialCreator> MTLLoader::load(const std::filesystem::path& path) {

    std::ifstream in(path);

    std::unordered_map<std::string, MatVariant>* info = nullptr;
    MaterialsInfo materialsInfo;
    size_t strayStatements = 0;

    std::string line;
    bool firstLine = true;
    while (std::getline(in, line)) {

        // A UTF-8 byte order mark would be part of the first key ("\xEF\xBB\xBFnewmtl").
        if (firstLine) {
            firstLine = false;
            if (line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
        }

        utils::trimInplace(line);

        if (line.empty() || line.front() == '#') {
            continue;
        }

        auto pos = line.find(' ');

        auto key = (pos != std::string::npos) ? line.substr(0, pos) : line;
        utils::toLowerInplace(key);

        auto value = (pos != std::string::npos) ? line.substr(pos + 1) : "";
        utils::trimInplace(value);

        if (key == "newmtl") {

            materialsInfo[value] = std::unordered_map<std::string, MatVariant>{{"name", value}};
            info = &materialsInfo[value];

        } else if (!info) {

            // Before the first newmtl there is no material for it to describe.
            ++strayStatements;

        } else {

            if (key == "ka" || key == "kd" || key == "ks" || key == "ke") {

                auto rgb = parseColor(value);
                if (rgb.empty()) {
                    THREEPP_LOG(kLog, Warn) << path.string() << ": '" << line
                                            << "' is not a colour of one or three numbers and is skipped";
                } else {
                    (*info)[key] = std::move(rgb);
                }

            } else {

                (*info)[key] = value;
            }
        }
    }

    if (strayStatements > 0) {
        THREEPP_LOG(kLog, Warn) << path.string() << ": " << strayStatements
                                << " statements come before the first newmtl and are skipped";
    }

    auto materialCreator = std::make_shared<MaterialCreator>(resourcePath_ ? *resourcePath_ : path.parent_path(), materialOptions);
    materialCreator->setMaterials(materialsInfo);

    return materialCreator;
}


MaterialsInfo MaterialCreator::convert(const MaterialsInfo& mi) {

    if (!options) return mi;

    // As three.js's MaterialCreator.convert: every property is kept, under its
    // lower-cased name; Kd, Ka and Ks are divided by 255 under normalizeRGB and
    // left out when all three are zero under ignoreZeroRGBs.
    MaterialsInfo converted;

    for (const auto& [key, mat] : mi) {

        auto& covMat = converted[key];

        for (const auto& [prop, value] : mat) {

            const auto lprop = utils::toLower(prop);
            MatVariant v = value;

            if ((lprop == "kd" || lprop == "ka" || lprop == "ks") && std::holds_alternative<std::vector<float>>(v)) {

                auto& rgb = std::get<std::vector<float>>(v);

                if (options->normalizeRGB) {
                    for (auto& c : rgb) c /= 255;
                }

                if (options->ignoreZeroRGBs && rgb.size() >= 3 && rgb[0] == 0 && rgb[1] == 0 && rgb[2] == 0) {
                    continue;
                }
            }

            covMat[lprop] = std::move(v);
        }
    }

    return converted;
}

std::shared_ptr<Texture> MaterialCreator::loadTexture(const std::filesystem::path& path, std::optional<Mapping> mapping) {

    auto texture = TextureLoader().load(path);
    if (texture && mapping) {
        texture->mapping = *mapping;
    }
    return texture;
}

void MaterialCreator::createMaterial(const std::string& materialName) {

    // A name the .mtl does not define (a usemtl without a matching newmtl, or the
    // "" an .obj's faces carry before any usemtl) gets a default material, as in
    // three.js, whose createMaterial_ iterates the missing entry as empty.
    const auto found = materialsInfo.find(materialName);
    auto mat = found != materialsInfo.end() ? found->second : std::unordered_map<std::string, MatVariant>{};
    auto params = MeshPhongMaterial::create();
    params->name = materialName;
    params->side = side;

    std::function<void(const std::string&, const std::string&)> _setMapForType = [&](auto& mapType, auto& value) {
        if (getMapForType(*params, mapType)) return;

        auto texParams = getTextureParams(value, *params);
        auto map = loadTexture(baseUrl / texParams.url);
        // A file the .mtl names but that is not there (TextureLoader has said
        // so): the material keeps its colours, with no map in this slot.
        if (!map) return;

        // TextureLoader::load(path) tags NoColorSpace. The colour maps hold
        // sRGB-encoded colour (three.js's MTLLoader sets SRGBColorSpace on map and
        // emissiveMap); the others are data and are read as stored.
        if (mapType == "map" || mapType == "emissiveMap") {
            map->colorSpace = ColorSpace::sRGB;
        } else {
            map->colorSpace = ColorSpace::Linear;
        }

        map->repeat.copy(texParams.scale);
        map->offset.copy(texParams.offset);
        map->wrapS = wrap;
        map->wrapT = wrap;
        setMapForType(*params, mapType, map);
    };

    for (auto& [prop, value] : mat) {

        if (value.index() == 0 && std::get<std::string>(value).empty()) {
            continue;
        }

        auto lower = utils::toLower(prop);

        if (lower == "kd") {

            params->color.fromArray(std::get<std::vector<float>>(value));

        } else if (lower == "ks") {

            params->specular.fromArray(std::get<std::vector<float>>(value));

        } else if (lower == "ke") {

            params->emissive.fromArray(std::get<std::vector<float>>(value));

        } else if (lower == "map_kd") {

            _setMapForType("map", std::get<std::string>(value));

        } else if (lower == "map_ks") {

            _setMapForType("specularMap", std::get<std::string>(value));

        } else if (lower == "map_ke") {

            _setMapForType("emissiveMap", std::get<std::string>(value));

        } else if (lower == "norm") {

            _setMapForType("normalMap", std::get<std::string>(value));

        } else if (lower == "map_bump" || lower == "bump") {

            _setMapForType("bumpMap", std::get<std::string>(value));

        } else if (lower == "map_d") {

            _setMapForType("alphaMap", std::get<std::string>(value));
            params->transparent = true;

        } else if (lower == "ns") {

            params->shininess = utils::parseFloat(std::get<std::string>(value));

        } else if (lower == "d") {

            auto n = utils::parseFloat(std::get<std::string>(value));

            if (n < 1) {

                params->opacity = n;
                params->transparent = true;
            }

        } else if (lower == "tr") {

            auto n = utils::parseFloat(std::get<std::string>(value));

            if (options && options->invertTrProperty) {
                n = 1 - n;
            }

            if (n > 0) {

                params->opacity = 1 - n;
                params->transparent = true;
            }
        }
    }

    // After the loop, so an entry with no properties is registered too.
    materials[materialName] = params;
}
