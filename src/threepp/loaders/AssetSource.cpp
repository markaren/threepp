
#include "threepp/loaders/AssetSource.hpp"

#include "threepp/core/Object3D.hpp"
#include "threepp/utils/PathText.hpp"

#include <any>
#include <string>

using namespace threepp;


void threepp::setAssetSource(Object3D& object, const std::filesystem::path& path) {

    if (path.empty()) {
        clearAssetSource(object);
        return;
    }
    // Document text: UTF-8 with forward slashes, so a document written on
    // Windows resolves on Linux, and can be written at all when the path has a
    // letter outside ASCII.
    object.userData[assetSourceKey] = utils::pathToUtf8(path);
}

std::filesystem::path threepp::assetSource(const Object3D& object) {

    const auto it = object.userData.find(assetSourceKey);
    if (it == object.userData.end()) return {};
    if (it->second.type() != typeid(std::string)) return {};

    const auto& text = std::any_cast<const std::string&>(it->second);
    if (text.empty()) return {};

    return utils::pathFromUtf8(text);
}

bool threepp::isBuiltinAsset(const std::filesystem::path& source) {

    return utils::pathToUtf8(source) == builtinHumanoid;
}

void threepp::clearAssetSource(Object3D& object) {

    object.userData.erase(assetSourceKey);
}
