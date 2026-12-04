
#include <catch2/catch_test_macros.hpp>

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

using namespace threepp;

TEST_CASE("BufferAttribute reports count from array size and itemSize") {

    auto attr = FloatBufferAttribute::create(std::vector<float>{0, 1, 2, 3, 4, 5}, 3);

    CHECK(attr->itemSize() == 3);
    CHECK(attr->count() == 2);
}

TEST_CASE("BufferAttribute accessors address elements by itemSize") {

    auto attr = FloatBufferAttribute::create(std::vector<float>{1, 2, 3, 4, 5, 6}, 3);

    CHECK(attr->getX(0) == 1);
    CHECK(attr->getY(0) == 2);
    CHECK(attr->getZ(0) == 3);
    CHECK(attr->getX(1) == 4);
    CHECK(attr->getZ(1) == 6);

    attr->setXYZ(0, 7, 8, 9);
    CHECK(attr->getX(0) == 7);
    CHECK(attr->getZ(0) == 9);
    // Writing element 0 must not disturb element 1.
    CHECK(attr->getX(1) == 4);
}

// applyMatrix4 and friends used to write through two shared `inline static`
// scratch vectors, so transforming two attributes concurrently produced
// interleaved garbage. The scratch is function-local now; this pins that.
TEST_CASE("BufferAttribute transforms are safe on concurrent attributes") {

    constexpr int kVerts = 100000;
    constexpr int kThreads = 4;

    std::vector<std::unique_ptr<FloatBufferAttribute>> attrs;
    for (int t = 0; t < kThreads; ++t) {
        std::vector<float> data;
        data.reserve(kVerts * 3);
        for (int i = 0; i < kVerts; ++i) {
            data.insert(data.end(), {static_cast<float>(t), static_cast<float>(t), static_cast<float>(t)});
        }
        attrs.push_back(FloatBufferAttribute::create(std::move(data), 3));
    }

    // Each thread translates its own attribute by a distinct offset. They wait
    // for one another first: shared scratch only shows while two threads are
    // inside applyMatrix4 at once, and a thread takes longer to spawn than a
    // small attribute takes to transform.
    std::atomic<int> arrived{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&attrs, &arrived, t] {
            Matrix4 m;
            m.setPosition(static_cast<float>(100 * t), 0, 0);
            ++arrived;
            while (arrived.load() < kThreads) std::this_thread::yield();
            attrs[t]->applyMatrix4(m);
        });
    }
    for (auto& th : threads) th.join();

    for (int t = 0; t < kThreads; ++t) {
        const float expectedX = static_cast<float>(t) + static_cast<float>(100 * t);
        int wrong = 0;
        for (int i = 0; i < kVerts; ++i) {
            if (attrs[t]->getX(i) != expectedX || attrs[t]->getY(i) != static_cast<float>(t)) ++wrong;
        }
        INFO("attribute " << t);
        CHECK(wrong == 0);
    }
}

// --- narrow attribute types -------------------------------------------------

TEST_CASE("Narrow attributes report their scalar type and byte footprint") {

    auto normals = Int16BufferAttribute::create(std::vector<std::int16_t>{32767, 0, 0, 0, 32767, 0}, 3, true);
    auto uvs = Uint16BufferAttribute::create(std::vector<std::uint16_t>{0, 0, 65535, 65535}, 2, true);
    auto colors = Uint8BufferAttribute::create(std::vector<std::uint8_t>{255, 128, 0}, 3, true);

    CHECK(normals->type() == AttributeType::Int16);
    CHECK(uvs->type() == AttributeType::UInt16);
    CHECK(colors->type() == AttributeType::UInt8);

    CHECK(normals->count() == 2);
    CHECK(normals->normalized());

    // The whole point: a 2-vertex normal attribute costs 12 bytes, not 24.
    CHECK(normals->byteLength() == 12);
    CHECK(uvs->byteLength() == 8);
    CHECK(colors->byteLength() == 3);

    CHECK(bytesPerElement(AttributeType::Float) == 4);
    CHECK(bytesPerElement(AttributeType::Int16) == 2);
    CHECK(bytesPerElement(AttributeType::UInt8) == 1);
}

TEST_CASE("denormalize follows the UNORM/SNORM conversion rules") {

    CHECK(denormalize(255.f, AttributeType::UInt8) == 1.f);
    CHECK(denormalize(0.f, AttributeType::UInt8) == 0.f);
    CHECK(denormalize(65535.f, AttributeType::UInt16) == 1.f);
    CHECK(denormalize(32767.f, AttributeType::Int16) == 1.f);

    // SNORM clamps the extra negative code point to -1 rather than -1.000030.
    CHECK(denormalize(-32768.f, AttributeType::Int16) == -1.f);
    CHECK(denormalize(-127.f, AttributeType::Int8) == -1.f);

    // Float attributes pass through untouched.
    CHECK(denormalize(7.5f, AttributeType::Float) == 7.5f);
}

TEST_CASE("cloneUntyped preserves the scalar type instead of widening") {

    auto narrow = Uint16BufferAttribute::create(std::vector<std::uint16_t>{1, 2, 3, 4}, 2, true);

    auto copy = narrow->cloneUntyped();

    REQUIRE(copy != nullptr);
    CHECK(copy->type() == AttributeType::UInt16);
    CHECK(copy->byteLength() == narrow->byteLength());
    CHECK(copy->normalized());
    CHECK(copy->itemSize() == 2);
}

TEST_CASE("FloatAttributeView is zero-copy for float attributes") {

    auto attr = FloatBufferAttribute::create(std::vector<float>{1, 2, 3, 4, 5, 6}, 3);

    FloatAttributeView view(attr.get());

    REQUIRE(static_cast<bool>(view));
    CHECK_FALSE(view.widened());
    // Points straight at the attribute's own storage — no allocation, no copy.
    CHECK(view.data() == attr->array().data());
    CHECK(view.size() == 6);
    CHECK(view.itemSize() == 3);
    CHECK(view.count() == 2);
}

TEST_CASE("FloatAttributeView widens and denormalizes narrow attributes") {

    auto colors = Uint8BufferAttribute::create(std::vector<std::uint8_t>{255, 128, 0}, 3, true);

    FloatAttributeView view(colors.get());

    REQUIRE(static_cast<bool>(view));
    CHECK(view.widened());
    CHECK(view.size() == 3);
    CHECK(view[0] == 1.f);
    CHECK(view[1] == 128.f / 255.f);
    CHECK(view[2] == 0.f);
}

TEST_CASE("FloatAttributeView leaves un-normalized narrow values raw") {

    auto indices = Uint16BufferAttribute::create(std::vector<std::uint16_t>{3, 7, 11, 0}, 4, false);

    FloatAttributeView view(indices.get());

    REQUIRE(static_cast<bool>(view));
    CHECK(view[0] == 3.f);
    CHECK(view[1] == 7.f);
    CHECK(view[2] == 11.f);
}

TEST_CASE("FloatAttributeView survives being moved") {

    auto colors = Uint8BufferAttribute::create(std::vector<std::uint8_t>{255, 0, 255}, 3, true);

    FloatAttributeView original(colors.get());
    FloatAttributeView moved(std::move(original));

    // The widened storage moved with it; data() must follow, not dangle.
    REQUIRE(static_cast<bool>(moved));
    CHECK(moved.widened());
    CHECK(moved[0] == 1.f);
    CHECK(moved[2] == 1.f);
}

TEST_CASE("FloatAttributeView of a null attribute is empty") {

    FloatAttributeView view(nullptr);

    CHECK_FALSE(static_cast<bool>(view));
    CHECK(view.size() == 0);
}

TEST_CASE("InterleavedBufferAttribute clones to a de-interleaved attribute with its data") {

    // Two vertices of (x, y, z, u, v), stride 5.
    auto buffer = InterleavedBuffer::create(std::vector<float>{0, 1, 2, 10, 11,
                                                               3, 4, 5, 12, 13},
                                            5);
    InterleavedBufferAttribute position(buffer, 3, 0, false);
    InterleavedBufferAttribute uv(buffer, 2, 3, false);

    REQUIRE(position.count() == 2);

    // The inherited clone copied the (empty) array_ and a count of 0.
    auto p = position.clone();
    REQUIRE(p->count() == 2);
    CHECK(p->itemSize() == 3);
    CHECK(p->getX(0) == 0);
    CHECK(p->getZ(0) == 2);
    CHECK(p->getX(1) == 3);
    CHECK(p->getZ(1) == 5);

    auto u = uv.cloneUntyped();
    REQUIRE(u->count() == 2);
    auto* uf = dynamic_cast<TypedBufferAttribute<float>*>(u.get());
    REQUIRE(uf);
    CHECK(uf->getX(0) == 10);
    CHECK(uf->getY(1) == 13);

    // The clone owns its data: writing to it leaves the shared buffer alone.
    p->setX(0, 99.f);
    CHECK(position.getX(0) == 0);
}

TEST_CASE("items() strides through packed and interleaved storage alike") {

    auto plain = FloatBufferAttribute::create(std::vector<float>{0, 1, 2, 3, 4, 5}, 3);
    const auto p = plain->items();
    CHECK(p.data == plain->array().data());
    CHECK(p.stride == 3);
    CHECK(p.count == 2);
    CHECK(p.data[1 * p.stride + 2] == 5);

    // Two vertices of (x, y, z, u, v), stride 5; the uv starts at 3.
    auto buffer = InterleavedBuffer::create(std::vector<float>{0, 1, 2, 10, 11, 3, 4, 5, 12, 13}, 5);
    InterleavedBufferAttribute uv(buffer, 2, 3, false);
    const auto u = uv.items();
    CHECK(u.data == buffer->array().data() + 3);
    CHECK(u.stride == 5);
    CHECK(u.count == 2);
    CHECK(u.data[1 * u.stride + 0] == 12);
    CHECK(u.data[1 * u.stride + 1] == 13);
}

TEST_CASE("items() stops where a shrunk array ends") {

    auto attr = FloatBufferAttribute::create(std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8}, 3);
    REQUIRE(attr->count() == 3);

    // count() still says 3; only one whole item is left to loop over.
    attr->array().resize(5);
    CHECK(attr->items().count == 1);

    attr->array().clear();
    CHECK(attr->items().count == 0);
    CHECK(attr->items().data == nullptr);
}

TEST_CASE("A transform leaves an attribute without z alone") {

    auto uv = FloatBufferAttribute::create(std::vector<float>{0.25f, 0.5f, 0.75f, 1.f}, 2);

    Matrix4 m;
    m.makeTranslation(1, 2, 3);
    uv->applyMatrix4(m);
    uv->transformDirection(m);

    CHECK(uv->array() == std::vector<float>{0.25f, 0.5f, 0.75f, 1.f});
}

// The transforms used to count with the private count_, which an interleaved
// attribute leaves at 0 (its elements live in the shared buffer), so every
// transform of one did nothing.
TEST_CASE("InterleavedBufferAttribute transforms stride through the shared buffer") {

    // Two vertices of (x, y, z, u, v), stride 5.
    auto buffer = InterleavedBuffer::create(std::vector<float>{0, 1, 2, 10, 11,
                                                               3, 4, 5, 12, 13},
                                            5);
    InterleavedBufferAttribute position(buffer, 3, 0, false);

    Matrix4 m;
    m.makeTranslation(1, 2, 3);
    position.applyMatrix4(m);

    CHECK(position.getX(0) == 1);
    CHECK(position.getY(0) == 3);
    CHECK(position.getZ(0) == 5);
    CHECK(position.getX(1) == 4);
    CHECK(position.getZ(1) == 8);

    // The uv between the positions is left alone.
    const auto& raw = buffer->array();
    CHECK(raw[3] == 10);
    CHECK(raw[4] == 11);
    CHECK(raw[8] == 12);
    CHECK(raw[9] == 13);
}

// The same items, packed and interleaved, must transform to the same bits,
// and the interleaved one must leave the values between its items alone.
TEST_CASE("Packed and interleaved attributes transform alike") {

    const std::vector<float> xyz{0.3f, -1.7f, 2.9f, 4.1f, 0.05f, -3.3f, -0.6f, 7.25f, 1.125f};

    std::vector<float> strided;
    for (size_t i = 0; i < xyz.size(); i += 3) {
        strided.insert(strided.end(), {xyz[i], xyz[i + 1], xyz[i + 2], -9.f});
    }

    Matrix4 m;
    m.makeRotationAxis(Vector3(1, 2, 3).normalize(), 0.8f).scale(Vector3(1.5f, 0.5f, 2.f));
    m.elements[12] = 0.75f;
    m.elements[13] = -2.f;
    Matrix3 normalMatrix;
    normalMatrix.getNormalMatrix(m);

    auto plain = FloatBufferAttribute::create(xyz, 3);
    auto buffer = InterleavedBuffer::create(strided, 4);
    InterleavedBufferAttribute interleaved(buffer, 3, 0, false);
    REQUIRE(interleaved.items().stride == 4);

    for (auto* a : {static_cast<FloatBufferAttribute*>(plain.get()), static_cast<FloatBufferAttribute*>(&interleaved)}) {
        a->applyMatrix4(m);
        a->applyNormalMatrix(normalMatrix);
        a->transformDirection(m);
        a->applyMatrix3(normalMatrix);
    }

    for (int i = 0; i < 3; ++i) {
        CHECK(plain->getX(i) == interleaved.getX(i));
        CHECK(plain->getY(i) == interleaved.getY(i));
        CHECK(plain->getZ(i) == interleaved.getZ(i));
        CHECK(buffer->array()[i * 4 + 3] == -9.f);
    }
}

TEST_CASE("A cloned Sprite geometry keeps its corners") {

    auto sprite = Sprite::create();
    auto geometry = sprite->geometry()->clone();

    auto* position = geometry->getAttribute<float>("position");
    REQUIRE(position);
    REQUIRE(position->count() == 4);
    CHECK(position->getX(0) == -0.5f);
    CHECK(position->getX(1) == 0.5f);
    CHECK(position->getY(2) == 0.5f);

    auto* uv = geometry->getAttribute<float>("uv");
    REQUIRE(uv);
    REQUIRE(uv->count() == 4);
    CHECK(uv->getX(1) == 1.f);
    CHECK(uv->getY(2) == 1.f);
}
