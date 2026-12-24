// https://github.com/mrdoob/three.js/blob/r129/src/core/BufferGeometry.js

#ifndef THREEPP_BUFFERGEOMETRY_HPP
#define THREEPP_BUFFERGEOMETRY_HPP

#include "threepp/math/Box3.hpp"
#include "threepp/math/Sphere.hpp"

#include "threepp/core/EventDispatcher.hpp"

#include "threepp/core/BufferAttribute.hpp"

#include <atomic>
#include <optional>
#include <unordered_map>

namespace threepp {

    class BufferGeometry: public EventDispatcher {

    public:
        // Atomic, and 1-based as before (fetch_add returns the OLD value, so the
        // +1 preserves the original `++_id` numbering). See Object3D::id for why:
        // loaders build geometries on a detached worker thread.
        const unsigned int id{_id.fetch_add(1, std::memory_order_relaxed) + 1};

        // Automatically assigned; only serialization round-trips (ObjectLoader)
        // have a reason to overwrite it.
        std::string uuid;

        std::string name;

        bool morphTargetsRelative{false};

        std::vector<GeometryGroup> groups;

        std::optional<Box3> boundingBox;
        std::optional<Sphere> boundingSphere;

        DrawRange drawRange{0, std::numeric_limits<int>::max() / 2};

    private:
        // Kept beside drawRange: a renderer reads the two of every mesh every frame, so they share a cache line.
        unsigned int attributesVersion_ = 0;// see attributesVersion()

    public:
        BufferGeometry();

        BufferGeometry(const BufferGeometry&) = delete;
        BufferGeometry& operator=(const BufferGeometry&) = delete;
        BufferGeometry(BufferGeometry&&) = delete;
        BufferGeometry& operator=(BufferGeometry&&) = delete;

        [[nodiscard]] virtual const std::string& type() const;

        [[nodiscard]] bool hasIndex() const;

        IntBufferAttribute* getIndex();

        [[nodiscard]] const IntBufferAttribute* getIndex() const;

        template<class ArrayLike>
        BufferGeometry& setIndex(const ArrayLike& index) {

            this->index_ = IntBufferAttribute::create(index, 1);
            ++attributesVersion_;

            return *this;
        }

        // Move overload: takes ownership of the index array without copying it.
        // Preferred by overload resolution for rvalue std::vector<unsigned int>
        // arguments (an exact non-template match beats the ArrayLike template),
        // so `setIndex(std::move(indices))` moves rather than copies.
        BufferGeometry& setIndex(std::vector<unsigned int>&& index) {

            this->index_ = IntBufferAttribute::create(std::move(index), 1);
            ++attributesVersion_;

            return *this;
        }

        // Internal STRUCTURAL version of the attribute set: bumped whenever an
        // attribute (or the index, or a morph-attribute list) is added,
        // replaced or removed — NOT when attribute *contents* mutate (that is
        // BufferAttribute::version). Renderers use it to cache attribute
        // lookups safely across frames: an unchanged value guarantees the
        // attribute map still holds the same objects, so cached pointers
        // cannot dangle. Plain polling — no user action ever required.
        [[nodiscard]] unsigned int attributesVersion() const { return attributesVersion_; }

        BufferAttribute* getAttribute(const std::string& name);

        [[nodiscard]] const BufferAttribute* getAttribute(const std::string& name) const;

        template<class T>
        TypedBufferAttribute<T>* getAttribute(const std::string& name) {

            return dynamic_cast<TypedBufferAttribute<T>*>(getAttribute(name));
        }

        template<class T>
        const TypedBufferAttribute<T>* getAttribute(const std::string& name) const {

            return dynamic_cast<const TypedBufferAttribute<T>*>(getAttribute(name));
        }

        std::vector<std::shared_ptr<BufferAttribute>>* getMorphAttribute(const std::string& name);

        std::vector<std::shared_ptr<BufferAttribute>>* getOrCreateMorphAttribute(const std::string& name);

        [[nodiscard]] const std::unordered_map<std::string, std::shared_ptr<BufferAttribute>>& getAttributes() const;

        void setAttribute(const std::string& name, std::shared_ptr<BufferAttribute> attribute);

        void deleteAttribute(const std::string& name);

        [[nodiscard]] bool hasAttribute(const std::string& name) const;

        [[nodiscard]] const std::unordered_map<std::string, std::vector<std::shared_ptr<BufferAttribute>>>& getMorphAttributes() const;

        void addGroup(int start, int count, unsigned int materialIndex = 0);

        void clearGroups();

        BufferGeometry& setDrawRange(int start, int count);

        BufferGeometry& applyMatrix4(const Matrix4& matrix);

        BufferGeometry& applyQuaternion(const Quaternion& q);

        BufferGeometry& rotateX(float angle);

        BufferGeometry& rotateY(float angle);

        BufferGeometry& rotateZ(float angle);

        BufferGeometry& translate(float x, float y, float z);

        BufferGeometry& scale(float x, float y, float z);

        BufferGeometry& center();

        BufferGeometry& setFromPoints(const std::vector<Vector2>& points);

        BufferGeometry& setFromPoints(const std::vector<Vector3>& points);

        void computeBoundingBox();

        void computeBoundingSphere();

        void normalizeNormals();

        [[nodiscard]] std::shared_ptr<BufferGeometry> toNonIndexed() const;

        void computeVertexNormals();

        void dispose();

        void copy(const BufferGeometry& source);

        [[nodiscard]] virtual std::shared_ptr<BufferGeometry> clone() const;

        ~BufferGeometry() override;

        static std::shared_ptr<BufferGeometry> create();

    private:
        std::unique_ptr<IntBufferAttribute> index_;
        std::unordered_map<std::string, std::shared_ptr<BufferAttribute>> attributes_;
        std::unordered_map<std::string, std::vector<std::shared_ptr<BufferAttribute>>> morphAttributes_;

        inline static std::atomic<unsigned int> _id{0};
    };

}// namespace threepp

#endif//THREEPP_BUFFERGEOMETRY_HPP
