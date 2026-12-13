// https://github.com/mrdoob/three.js/blob/r129/src/core/BufferAttribute.js

#ifndef THREEPP_BUFFER_ATTRIBUTE_HPP
#define THREEPP_BUFFER_ATTRIBUTE_HPP

#include "threepp/math/Box3.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/math/Vector4.hpp"

#include "threepp/constants.hpp"
#include "threepp/core/Assert.hpp"
#include "threepp/core/misc.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <typeinfo>
#include <vector>

namespace threepp {

    template<class T>
    class TypedBufferAttribute;

    // The scalar type backing a BufferAttribute's array.
    //
    // The narrow types exist to cut the resident cost of vertex data: a normal
    // stored as Int16 (normalized) is 3x6=6 bytes instead of 12, a UV as UInt16
    // is 4 instead of 8, and a vertex colour as UInt8 is 3 instead of 12. See
    // compressAttributes() in BufferGeometryUtils.hpp for the opt-in conversion.
    //
    // Narrow attributes carry raw integers; `normalized()` declares that the
    // consumer should map them onto [0,1] (unsigned) or [-1,1] (signed). getX()
    // and friends always return the *stored* value — use denormalize() or
    // attributeToFloatArray() when a float is wanted.
    enum class AttributeType {
        Float,
        UInt32,
        UInt16,
        Int16,
        UInt8,
        Int8
    };

    namespace detail {

        template<class T>
        struct AttributeTypeOf {
            static_assert(sizeof(T) == 0,
                          "TypedBufferAttribute supports float, unsigned int, "
                          "uint16_t, int16_t, uint8_t and int8_t only");
        };

        // clang-format off
        template<> struct AttributeTypeOf<float>         { static constexpr AttributeType value = AttributeType::Float;  };
        template<> struct AttributeTypeOf<unsigned int>  { static constexpr AttributeType value = AttributeType::UInt32; };
        template<> struct AttributeTypeOf<std::uint16_t> { static constexpr AttributeType value = AttributeType::UInt16; };
        template<> struct AttributeTypeOf<std::int16_t>  { static constexpr AttributeType value = AttributeType::Int16;  };
        template<> struct AttributeTypeOf<std::uint8_t>  { static constexpr AttributeType value = AttributeType::UInt8;  };
        template<> struct AttributeTypeOf<std::int8_t>   { static constexpr AttributeType value = AttributeType::Int8;   };
        // clang-format on

    }// namespace detail

    [[nodiscard]] constexpr size_t bytesPerElement(AttributeType type) {

        switch (type) {
            case AttributeType::Float:
            case AttributeType::UInt32: return 4;
            case AttributeType::UInt16:
            case AttributeType::Int16: return 2;
            case AttributeType::UInt8:
            case AttributeType::Int8: return 1;
        }
        return 0;
    }

    [[nodiscard]] constexpr bool isIntegral(AttributeType type) {

        return type != AttributeType::Float;
    }

    // Map a stored integer onto the range its `normalized` flag implies, matching
    // the OpenGL/Vulkan UNORM and SNORM conversion rules exactly. Float
    // attributes pass through untouched.
    [[nodiscard]] inline float denormalize(float value, AttributeType type) {

        switch (type) {
            case AttributeType::Float: return value;
            case AttributeType::UInt32: return value / 4294967295.f;
            case AttributeType::UInt16: return value / 65535.f;
            case AttributeType::Int16: return std::max(value / 32767.f, -1.f);
            case AttributeType::UInt8: return value / 255.f;
            case AttributeType::Int8: return std::max(value / 127.f, -1.f);
        }
        return value;
    }

    // An attribute's items as a strided run: item i's components start at
    // `data + i * stride`, so one loop covers a packed attribute (stride ==
    // itemSize) and an interleaved one (whose stride steps over the attributes
    // it shares a buffer with) alike. `count` stops where the storage ends.
    // See TypedBufferAttribute::items().
    //
    // Copy data and stride into local variables before a hot loop: MSVC does
    // not unroll a loop that reads them through the struct, or through a
    // structured binding of it (5-10% slower over a million vertices).
    template<class T>
    struct AttributeItems {

        T* data{};
        size_t stride{};
        size_t count{};
    };

    class BufferAttribute {

    public:
        UpdateRange updateRange{0, -1};

        unsigned int version = 0;

        // Unique to this attribute, never 0 and never used again. Its address is
        // neither: the attribute that replaces it in a geometry is often
        // allocated where it was, and starts at the same version. A renderer
        // files what it holds of an attribute under this.
        const std::uint64_t id = nextId();

        // For telling whether a copy of the contents is current: changes with
        // needsUpdate(), and is another one in another attribute.
        [[nodiscard]] std::uint32_t revision() const {

            return version + static_cast<std::uint32_t>(id) * 0x9E3779B1u;
        }

        BufferAttribute(const BufferAttribute&) = delete;
        BufferAttribute& operator=(const BufferAttribute&) = delete;

        [[nodiscard]] virtual int count() const = 0;

        // Type-erased access to the backing store. These let consumers that only
        // move bytes around — buffer uploads, geometry copies — stay agnostic of
        // the scalar type instead of enumerating every instantiation.
        [[nodiscard]] virtual AttributeType type() const = 0;

        [[nodiscard]] virtual const void* data() const = 0;

        [[nodiscard]] virtual size_t byteLength() const = 0;

        [[nodiscard]] virtual std::unique_ptr<BufferAttribute> cloneUntyped() const = 0;

        [[nodiscard]] int itemSize() const {

            return itemSize_;
        }

        [[nodiscard]] bool normalized() const {

            return normalized_;
        }

        [[nodiscard]] DrawUsage getUsage() const {

            return usage_;
        }

        void needsUpdate() {

            ++version;
        }

        void setUsage(DrawUsage value) {

            this->usage_ = value;
        }

        template<class T>
        TypedBufferAttribute<T>* typed() {

            return dynamic_cast<TypedBufferAttribute<T>*>(this);
        }

        virtual ~BufferAttribute() = default;

    protected:
        int itemSize_{};
        bool normalized_{};

        DrawUsage usage_{DrawUsage::Static};

        BufferAttribute() = default;

        BufferAttribute(int itemSize, bool normalized)
            : itemSize_(itemSize), normalized_(normalized) {}

        void copy(const BufferAttribute& source) {

            this->itemSize_ = source.itemSize_;
            this->normalized_ = source.normalized_;

            this->usage_ = source.usage_;
        }

    private:
        static std::uint64_t nextId();
    };

    template<class T>
    class TypedBufferAttribute: public BufferAttribute {

    public:
        using value_type = T;

        static constexpr AttributeType scalarType = detail::AttributeTypeOf<T>::value;

        [[nodiscard]] int count() const override {

            return source_ ? source_->count_ : count_;
        }

        [[nodiscard]] AttributeType type() const override {

            return scalarType;
        }

        // For an InterleavedBufferAttribute: the whole buffer it shares.
        [[nodiscard]] const void* data() const override {

            return array().data();
        }

        [[nodiscard]] size_t byteLength() const override {

            return array().size() * sizeof(T);
        }

        [[nodiscard]] std::unique_ptr<BufferAttribute> cloneUntyped() const override {

            return clone();
        }

        // The storage the elements live in: the attribute's own array, or for
        // an InterleavedBufferAttribute the whole buffer it shares with the
        // attributes interleaved alongside it.
        [[nodiscard]] std::vector<T>& array() {

            return source_ ? source_->array_ : array_;
        }

        [[nodiscard]] const std::vector<T>& array() const {

            return source_ ? source_->array_ : array_;
        }

        // The items as a strided run, for loops over the whole attribute: they
        // index the storage directly instead of calling an accessor per
        // component. count is count(), or fewer if the storage has been
        // shrunk since.
        [[nodiscard]] AttributeItems<T> items() {

            auto& storage = array();
            const size_t n = itemsHeld(storage.size());

            return {n ? storage.data() + offset_ : nullptr, stride_, n};
        }

        [[nodiscard]] AttributeItems<const T> items() const {

            const auto& storage = array();
            const size_t n = itemsHeld(storage.size());

            return {n ? storage.data() + offset_ : nullptr, stride_, n};
        }

        // The scratch vectors below are deliberately function-local. They used to
        // be shared `inline static` members, which made every one of these
        // transforms a data race when two threads processed different geometries
        // at once (loaders and sensor code do exactly that). A 12-byte stack
        // local is also cheaper than thread-local storage.
        TypedBufferAttribute<T>& applyMatrix3(const Matrix3& m) {

            if (this->itemSize_ == 2) {

                const auto items = this->items();
                T* const data = items.data;
                const size_t stride = items.stride;

                Vector2 v;
                for (size_t i = 0, n = items.count; i < n; i++) {

                    T* a = data + i * stride;

                    v.x = a[0];
                    v.y = a[1];
                    v.applyMatrix3(m);

                    a[0] = static_cast<T>(v.x);
                    a[1] = static_cast<T>(v.y);
                }

            } else if (this->itemSize_ == 3) {

                transformXYZ([&m](Vector3& v) { v.applyMatrix3(m); });
            }

            return *this;
        }

        TypedBufferAttribute<T>& applyMatrix4(const Matrix4& m) {

            transformXYZ([&m](Vector3& v) { v.applyMatrix4(m); });

            return *this;
        }

        TypedBufferAttribute<T>& applyNormalMatrix(const Matrix3& m) {

            transformXYZ([&m](Vector3& v) { v.applyNormalMatrix(m); });

            return *this;
        }

        TypedBufferAttribute<T>& transformDirection(const Matrix4& m) {

            transformXYZ([&m](Vector3& v) { v.transformDirection(m); });

            return *this;
        }

        // The per-value accessors are plain inline functions: an interleaved
        // attribute differs only in stride_, offset_ and source_. They used to
        // be virtual (overridden for the interleaved case), which made every
        // loop through them an indirect call per component.
        [[nodiscard]] T getX(size_t index) const {

            checkAccess(index, 0);
            return element(index, 0);
        }

        TypedBufferAttribute<T>& setX(size_t index, T x) {

            checkAccess(index, 0);
            element(index, 0) = x;

            return *this;
        }

        [[nodiscard]] T getY(size_t index) const {

            checkAccess(index, 1);
            return element(index, 1);
        }

        TypedBufferAttribute<T>& setY(size_t index, T y) {

            checkAccess(index, 1);
            element(index, 1) = y;

            return *this;
        }

        [[nodiscard]] T getZ(size_t index) const {

            checkAccess(index, 2);
            return element(index, 2);
        }

        TypedBufferAttribute<T>& setZ(size_t index, T z) {

            checkAccess(index, 2);
            element(index, 2) = z;

            return *this;
        }

        [[nodiscard]] T getW(size_t index) const {

            checkAccess(index, 3);
            return element(index, 3);
        }

        TypedBufferAttribute<T>& setW(size_t index, T w) {

            checkAccess(index, 3);
            element(index, 3) = w;

            return *this;
        }

        TypedBufferAttribute<T>& setXY(size_t index, T x, T y) {

            checkAccess(index, 1);
            T* e = &element(index, 0);

            e[0] = x;
            e[1] = y;

            return *this;
        }

        TypedBufferAttribute<T>& setXYZ(size_t index, T x, T y, T z) {

            checkAccess(index, 2);
            T* e = &element(index, 0);

            e[0] = x;
            e[1] = y;
            e[2] = z;

            return *this;
        }

        TypedBufferAttribute<T>& setXYZW(size_t index, T x, T y, T z, T w) {

            checkAccess(index, 3);
            T* e = &element(index, 0);

            e[0] = x;
            e[1] = y;
            e[2] = z;
            e[3] = w;

            return *this;
        }

        void setFromBufferAttribute(Vector2& target, size_t index) const {

            target.x = getX(index);
            target.y = getY(index);
        }

        void setFromBufferAttribute(Vector3& target, size_t index) const {

            target.x = getX(index);
            target.y = getY(index);
            target.z = getZ(index);
        }

        void setFromBufferAttribute(Vector4& target, size_t index) const {

            target.x = getX(index);
            target.y = getY(index);
            target.z = getZ(index);
            target.w = getW(index);
        }

        void setFromBufferAttribute(Box3& target) const {

            auto minX = +Infinity<float>;
            auto minY = +Infinity<float>;
            auto minZ = +Infinity<float>;

            auto maxX = -Infinity<float>;
            auto maxY = -Infinity<float>;
            auto maxZ = -Infinity<float>;

            // An attribute with fewer than three components has no z, and its
            // box is left empty.
            if (this->itemSize_ >= 3) {

                const auto items = this->items();
                const T* const data = items.data;
                const size_t stride = items.stride;

                for (size_t i = 0, n = items.count; i < n; i++) {

                    const T* a = data + i * stride;

                    const auto x = a[0];
                    const auto y = a[1];
                    const auto z = a[2];

                    if (x < minX) minX = x;
                    if (y < minY) minY = y;
                    if (z < minZ) minZ = z;

                    if (x > maxX) maxX = x;
                    if (y > maxY) maxY = y;
                    if (z > maxZ) maxZ = z;
                }
            }

            target.set(minX, minY, minZ, maxX, maxY, maxZ);
        }

        // The copy owns its elements, packed, however the source stores them:
        // an interleaved source's items are gathered out of the buffer it
        // shares. (Copying the source's own array_, which an interleaved
        // attribute leaves empty, is how a cloned Sprite once lost its corners.)
        void copy(const TypedBufferAttribute& source) {

            if (source.source_) {

                const auto items = source.items();
                const auto size = static_cast<size_t>(source.itemSize_);

                std::vector<T> packed(items.count * size);
                for (size_t i = 0; i < items.count; i++) {

                    std::copy_n(items.data + i * items.stride, size, packed.data() + i * size);
                }

                BufferAttribute::copy(source);
                this->count_ = static_cast<int>(items.count);
                this->array_ = std::move(packed);

            } else {

                BufferAttribute::copy(source);
                this->count_ = source.count_;
                this->array_ = source.array_;
            }

            this->source_ = nullptr;
            this->stride_ = static_cast<size_t>(this->itemSize_);
            this->offset_ = 0;
        }

        [[nodiscard]] std::unique_ptr<TypedBufferAttribute> clone() const {
            auto clone = std::unique_ptr<TypedBufferAttribute>(new TypedBufferAttribute());
            clone->copy(*this);

            return clone;
        }

        static std::unique_ptr<TypedBufferAttribute> create(std::initializer_list<T>&& array, int itemSize, bool normalized = false) {

            return create(std::vector<T>{array.begin(), array.end()}, itemSize, normalized);
        }

        template<std::ranges::range Range>
        static std::unique_ptr<TypedBufferAttribute> create(const Range& range, int itemSize, bool normalized = false) {

            return std::unique_ptr<TypedBufferAttribute>(new TypedBufferAttribute({std::ranges::begin(range), std::ranges::end(range)}, itemSize, normalized));
        }

        // Move overload: takes ownership of `array` without copying its contents.
        // Loaders that decode large attribute/index arrays should prefer this to
        // avoid a transient duplicate of every buffer. Disambiguated from the
        // std::ranges::range template above via a distinct rvalue-vector signature.
        static std::unique_ptr<TypedBufferAttribute> create(std::vector<T>&& array, int itemSize, bool normalized = false) {

            return std::unique_ptr<TypedBufferAttribute>(new TypedBufferAttribute(std::move(array), itemSize, normalized));
        }

    protected:
        TypedBufferAttribute() = default;

        TypedBufferAttribute(const std::vector<T>& array, int count): array_(array), count_(count) {}

        TypedBufferAttribute(const std::vector<T>& array, int itemSize, bool normalized)
            : BufferAttribute(itemSize, normalized), array_(array), count_(array_.size() / itemSize),
              stride_(static_cast<size_t>(itemSize)) {
            checkShape();
        }

        TypedBufferAttribute(std::vector<T>&& array, int itemSize, bool normalized)
            : BufferAttribute(itemSize, normalized), array_(std::move(array)), count_(static_cast<int>(array_.size()) / itemSize),
              stride_(static_cast<size_t>(itemSize)) {
            checkShape();
        }

        // A view of `source`'s items: item i at offset + i * stride of its
        // array. How an InterleavedBufferAttribute reads the buffer it shares,
        // which it also keeps alive.
        TypedBufferAttribute(TypedBufferAttribute& source, int itemSize, size_t stride, size_t offset, bool normalized)
            : BufferAttribute(itemSize, normalized), source_(&source), stride_(stride), offset_(offset) {}

        void checkShape() const {

            THREEPP_ASSERT_MSG(this->itemSize_ > 0, "BufferAttribute: itemSize must be positive");
            THREEPP_ASSERT_MSG(this->array_.size() % static_cast<size_t>(this->itemSize_) == 0,
                               "BufferAttribute: array size is not a multiple of itemSize");
        }

    private:
        std::vector<T> array_;
        int count_{};

        // Where the elements are: array_, stride_ values apart (itemSize for an
        // attribute that owns its storage), or, for an InterleavedBufferAttribute,
        // the array of the buffer `source_`, from offset_ on.
        TypedBufferAttribute* source_{};
        size_t stride_{};
        size_t offset_{};

        [[nodiscard]] T& element(size_t index, size_t component) {

            return array()[index * stride_ + offset_ + component];
        }

        [[nodiscard]] const T& element(size_t index, size_t component) const {

            return array()[index * stride_ + offset_ + component];
        }

        // count(), or the whole items `size` stored values hold from offset_
        // on if that is fewer. Reads count_ directly rather than through the
        // virtual count(), so items() stays small enough to inline.
        [[nodiscard]] size_t itemsHeld(size_t size) const {

            const auto itemSize = static_cast<size_t>(this->itemSize_);
            if (this->itemSize_ <= 0 || stride_ == 0 || size < offset_ + itemSize) return 0;

            const auto count = static_cast<size_t>(source_ ? source_->count_ : count_);

            return std::min(count, (size - offset_ - itemSize) / stride_ + 1);
        }

        // Runs `f` on the first three components of every item and writes the
        // result back. An attribute with fewer than three components has no z
        // and is left alone.
        template<class F>
        void transformXYZ(F&& f) {

            if (this->itemSize_ < 3) return;

            const auto items = this->items();
            T* const data = items.data;
            const size_t stride = items.stride;

            Vector3 v;
            for (size_t i = 0, n = items.count; i < n; i++) {

                T* a = data + i * stride;

                v.x = a[0];
                v.y = a[1];
                v.z = a[2];

                f(v);

                a[0] = static_cast<T>(v.x);
                a[1] = static_cast<T>(v.y);
                a[2] = static_cast<T>(v.z);
            }
        }

        // Guards the two ways an element accessor goes wrong: reading past the
        // end of the array (undefined behaviour), and asking for a component the
        // attribute does not carry — getW() on an itemSize-3 attribute silently
        // returns the *next* vertex's X, which the bounds check alone misses.
        // Compiled out entirely unless THREEPP_ENABLE_ASSERTS.
        void checkAccess([[maybe_unused]] size_t index, [[maybe_unused]] int component) const {

#if THREEPP_ENABLE_ASSERTS
            THREEPP_ASSERT_MSG(this->itemSize_ > component,
                               "BufferAttribute: component index >= itemSize");
            THREEPP_ASSERT_MSG(index * stride_ + offset_ + static_cast<size_t>(component) < array().size(),
                               "BufferAttribute: element index out of range");
#endif
        }
    };

    typedef TypedBufferAttribute<unsigned int> IntBufferAttribute;
    typedef TypedBufferAttribute<float> FloatBufferAttribute;

    // Narrow attribute types. Pair these with `normalized = true` for directional
    // or [0,1] data so the renderer expands them on fetch at no bandwidth cost:
    //
    //   normal   -> Int16BufferAttribute,  normalized  (6 bytes/vertex, was 12)
    //   tangent  -> Int16BufferAttribute,  normalized  (8 bytes/vertex, was 16)
    //   uv       -> Uint16BufferAttribute, normalized  (4 bytes/vertex, was 8)
    //   color    -> Uint8BufferAttribute,  normalized  (3 bytes/vertex, was 12)
    //   skinIndex-> Uint16BufferAttribute, raw         (8 bytes/vertex, was 16)
    //
    // Positions are deliberately absent from that list: they need the dynamic
    // range of float unless the geometry is quantised against a known AABB.
    typedef TypedBufferAttribute<std::uint16_t> Uint16BufferAttribute;
    typedef TypedBufferAttribute<std::int16_t> Int16BufferAttribute;
    typedef TypedBufferAttribute<std::uint8_t> Uint8BufferAttribute;
    typedef TypedBufferAttribute<std::int8_t> Int8BufferAttribute;

    // A per-INSTANCE attribute: the vertex fetch advances once every
    // `meshPerAttribute` instances instead of once per vertex (glVertexAttrib-
    // Divisor). It lives in the geometry's ordinary attribute map alongside the
    // per-vertex ones, so it is uploaded and bound by the same code — only the
    // divisor differs, which GLBindingStates decides by dynamic_cast.
    //
    // `count()` is therefore the INSTANCE count, not the vertex count, and an
    // InstancedBufferAttribute only means anything on an InstancedBufferGeometry
    // (nothing else tells the renderer how many instances to draw).
    class InstancedBufferAttribute: public TypedBufferAttribute<float> {

    public:
        // Instances between advances. 1 is per-instance data, the only value
        // anything in this repo uses; three.js allows N for shared blocks.
        int meshPerAttribute = 1;

        static std::unique_ptr<InstancedBufferAttribute> create(std::vector<float>&& array, int itemSize,
                                                                int meshPerAttribute = 1) {

            return std::unique_ptr<InstancedBufferAttribute>(
                    new InstancedBufferAttribute(std::move(array), itemSize, meshPerAttribute));
        }

        // The base clone() builds a plain TypedBufferAttribute, which would drop
        // the divisor silently and turn a copied geometry into one that draws
        // instance 0 for every vertex. Overridden so BufferGeometry::clone, which
        // goes through cloneUntyped, keeps what makes this attribute what it is.
        [[nodiscard]] std::unique_ptr<BufferAttribute> cloneUntyped() const override {

            auto clone = std::unique_ptr<InstancedBufferAttribute>(
                    new InstancedBufferAttribute(std::vector<float>{}, itemSize_, meshPerAttribute));
            clone->copy(*this);

            return clone;
        }

    protected:
        InstancedBufferAttribute(std::vector<float>&& array, int itemSize, int meshPerAttribute)
            : TypedBufferAttribute<float>(std::move(array), itemSize, false),
              meshPerAttribute(meshPerAttribute) {}
    };

}// namespace threepp

#endif//THREEPP_BUFFER_ATTRIBUTE_HPP
