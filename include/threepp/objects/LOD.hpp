// https://github.com/mrdoob/three.js/blob/r129/src/objects/LOD.js

#ifndef THREEPP_LOD_HPP
#define THREEPP_LOD_HPP

#include "threepp/core/Object3D.hpp"


namespace threepp {

    class Camera;

    struct Level {

        float distance;
        Object3D* object;
        float hysteresis;

        Level(float distance, Object3D* object, float hysteresis = 0)
            : distance(distance), object(object), hysteresis(hysteresis) {}
    };

    class LOD: public Object3D {

    public:
        bool autoUpdate = true;

        [[nodiscard]] const std::string& type() const override;

        // Shows `object` from `distance` on. `hysteresis`, a fraction of that distance,
        // keeps the level while it is showing until the camera is that much nearer
        // than where it came in, so it does not flicker on the boundary.
        LOD& addLevel(Object3D& object, float distance = 0, float hysteresis = 0);

        LOD& addLevel(const std::shared_ptr<Object3D>& object, float distance = 0, float hysteresis = 0);

        // Removes the level at `distance` and its object. False when there is none.
        bool removeLevel(float distance);

        // Removing a level's object removes its level.
        void remove(Object3D& object) override;

        [[nodiscard]] size_t getCurrentLevel() const;

        [[nodiscard]] const std::vector<Level>& getLevels() const;

        // Called by the renderers for each LOD they meet, before it is drawn, unless autoUpdate is off.
        virtual void update(Camera& camera);

        void copy(const Object3D& source, bool recursive = false) override;

        static std::shared_ptr<LOD> create();

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        size_t _currentLevel = 0;
        std::vector<Level> levels;
    };

}// namespace threepp

#endif//THREEPP_LOD_HPP
