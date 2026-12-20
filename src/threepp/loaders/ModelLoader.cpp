
#include "threepp/loaders/ModelLoader.hpp"

#include "threepp/extras/character/HumanoidModel.hpp"
#include "threepp/loaders/AssetSource.hpp"
#include "threepp/loaders/ColladaLoader.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/loaders/OBJLoader.hpp"
#include "threepp/loaders/ObjectLoader.hpp"
#include "threepp/loaders/STLLoader.hpp"
#ifdef THREEPP_WITH_USD
#include "threepp/loaders/USDLoader.hpp"
#endif
#include "threepp/materials/MeshPhongMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

#include "threepp/utils/Log.hpp"
#include "threepp/utils/PathText.hpp"
#include <threepp/utils/StringUtils.hpp>

namespace {
    constinit threepp::log::Category kLog{"loader.model"};
}

using namespace threepp;

std::shared_ptr<Group> ModelLoader::load(const std::filesystem::path& path) {
    if (isBuiltinAsset(path)) return HumanoidModel::create();

    const auto ext = utils::toLower(path.extension().string());

    if (!exists(path)) {
        THREEPP_LOG(kLog, Error) << "Cannot load " << std::filesystem::absolute(path).string() << ": the file does not exist";
        return nullptr;
    }

    if (ext == ".json" || ext == ".tpz") {
        // A three.js "Object" JSON document, alone or in its archive - which is
        // to say, a scene the threepp EDITOR saved. The one format this
        // dispatch produced itself was the one it could not read back: every interchange format above
        // and below routed, and File > Save's own output fell through to
        // "unsupported extension".
        //
        // ObjectLoader hands back the document's ROOT, which for a saved scene
        // is a Scene - and a Scene is not a Group, so it is ADOPTED as the
        // group's child rather than cast or unwrapped. Unwrapping the children
        // instead would silently drop everything that lives ON the root
        // (environment, background, fog, the root's own userData); this way
        // the whole document survives, one level down, and a caller that wants
        // the scene properties reaches them with as<Scene>() on the child.
        // thread_local like every sibling below: loadAsync runs this on a
        // worker thread, and the instance is reused per thread. Safe for
        // ObjectLoader because both its fields reset per call - resourcePath_
        // defaults from the file being loaded, warnings_ clears at the start
        // of every parse.
        thread_local ObjectLoader loader;
        auto root = loader.load(path);
        if (!root) return nullptr;
        if (auto group = std::dynamic_pointer_cast<Group>(root)) return group;
        auto group = Group::create();
        group->name = root->name.empty() ? utils::pathToUtf8(path.stem()) : root->name;
        group->add(root);
        return group;
    }

    if (ext == ".obj") {
        thread_local OBJLoader loader;
        return loader.load(path);
    }

    if (ext == ".dae") {
        thread_local ColladaLoader loader;
        loader.setIgnoreUpDirection(ignoreUpDirection_);
        return loader.load(path);
    }

    if (ext == ".gltf" || ext == ".glb") {
        thread_local GLTFLoader loader;
        auto result = loader.load(path);
        if (result) {
            auto scene = result->scene;
            scene->animations = result->animations;
            return scene;
        }
        return nullptr;
    }

    if (ext == ".stl") {
        thread_local STLLoader loader;
        auto geometry = loader.load(path);
        if (!geometry) return nullptr;
        auto group = Group::create();
        group->add(Mesh::create(geometry, MeshPhongMaterial::create()));
        return group;
    }

#ifdef THREEPP_WITH_USD
    if (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz") {
        thread_local USDLoader loader;
        loader.setIgnoreUpDirection(ignoreUpDirection_);
        return loader.load(path);
    }
#endif

    THREEPP_LOG(kLog, Error) << "Cannot load " << path.string() << ": '" << ext << "' is not a model format threepp reads";
    return nullptr;
}

std::shared_ptr<AsyncGroup> ModelLoader::loadAsync(const std::filesystem::path& path) {
    return threepp::loadAsync(std::make_shared<ModelLoader>(*this), path);
}

ModelLoader& ModelLoader::setIgnoreUpDirection(bool ignore) {
    ignoreUpDirection_ = ignore;
    return *this;
}
