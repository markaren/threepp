
#ifndef THREEPP_ASYNCGROUP_HPP
#define THREEPP_ASYNCGROUP_HPP

#include "threepp/loaders/Loader.hpp"
#include "threepp/objects/Group.hpp"

#include <filesystem>
#include <functional>

namespace threepp {

    class AsyncGroup: public Group {

    public:
        using LoadedCallback = std::function<void(AsyncGroup&)>;

        [[nodiscard]] const std::string& type() const override;

        [[nodiscard]] bool isLoaded() const;

        [[nodiscard]] bool isLoading() const;

        // True once the loader threw or returned nothing. The reason is printed
        // when it happens; the group then stays empty, isLoaded() stays false,
        // and pending onLoaded callbacks are dropped rather than left waiting.
        [[nodiscard]] bool hasFailed() const;

        void onLoaded(LoadedCallback cb);

        void updateMatrixWorld(bool force = false) override;

        static std::shared_ptr<AsyncGroup> create();

        void deliverResult(std::shared_ptr<Group> result);
        void setLoading(bool value);

        ~AsyncGroup() override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        AsyncGroup();

        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

    std::shared_ptr<AsyncGroup> loadAsync(std::function<std::shared_ptr<Group>()> loadFn);

    // The background load shares the loader, so it outlives the caller's copy
    // of the pointer: loadAsync(std::make_shared<OBJLoader>(), path).
    template<typename LoaderT, typename... Args>
    std::shared_ptr<AsyncGroup> loadAsync(std::shared_ptr<LoaderT> loader, Args&&... args) {
        return loadAsync([loader = std::move(loader), ...args = std::forward<Args>(args)]() -> std::shared_ptr<Group> {
            return loader->load(args...);
        });
    }

}// namespace threepp

#endif//THREEPP_ASYNCGROUP_HPP
