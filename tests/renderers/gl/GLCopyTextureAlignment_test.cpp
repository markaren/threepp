// copyTextureToImage on a row stride that is not 4-byte aligned.
//
// The destination is resized to exactly width * height * channels — tightly
// packed. GL's default GL_PACK_ALIGNMENT is 4, so for any format and width whose
// row stride is not a multiple of 4 (RGB at any odd width), glGetTexImage pads
// every row out to the next 4-byte boundary. It therefore writes PAST the end of
// the vector, and what does land inside it is skewed by the growing padding.
//
// readPixels a few lines above already sets PACK_ALIGNMENT to 1 and says why;
// copyTextureToImage was missed.
//
// 5 x 4 RGB: rows are 15 bytes, so GL pads to 16 and wants 3*16 + 15 = 63 bytes
// against a 60-byte buffer — three bytes over, and rows 1..3 shifted by 1, 2 and
// 3 bytes respectively.

#include "gl_test_helpers.hpp"

namespace {

    constexpr int W = 5, H = 4, C = 3;

    // A pattern where every texel is distinguishable, so a one-byte shift is
    // unmistakable rather than plausible.
    std::vector<unsigned char> pattern() {
        std::vector<unsigned char> d(static_cast<size_t>(W) * H * C);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t i = (static_cast<size_t>(y) * W + x) * C;
                d[i + 0] = static_cast<unsigned char>(10 + x * 40);
                d[i + 1] = static_cast<unsigned char>(20 + y * 50);
                d[i + 2] = static_cast<unsigned char>(200 - x * 20 - y * 10);
            }
        return d;
    }

}// namespace

TEST_CASE("copyTextureToImage round-trips a non-4-aligned row stride") {

    const auto expected = pattern();

    auto tex = Texture::create(Image(std::vector<unsigned char>(expected), W, H));
    tex->format = Format::RGB;
    tex->generateMipmaps = false;
    tex->minFilter = Filter::Nearest;
    tex->magFilter = Filter::Nearest;
    // The upload side of the same convention: tightly packed source rows.
    tex->unpackAlignment = 1;
    tex->needsUpdate();

    GLRenderer renderer(glCanvas());
    renderer.copyTextureToImage(*tex);

    const auto& got = tex->image().data();
    REQUIRE(got.size() == expected.size());

    int wrong = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(int(got[i]) - int(expected[i])) > 1) ++wrong;
    }

    INFO("bytes differing after the round trip: " << wrong << " / " << expected.size());
    CHECK(wrong == 0);
}

// The upload side. A Texture or Image built by hand keeps unpackAlignment's default of 4
// (only the two loaders and DataTexture set it to 1), and the buffer it carries is tightly
// packed. For a row that is not a multiple of 4 bytes GL steps by the padded stride instead:
// every row after the first is read from the wrong place, and the last ones from past the
// end of the vector.
//
// 3 x 3 RGB: rows are 9 bytes, GL pads to 12 and wants 2 * 12 + 9 = 33 bytes against 27.

namespace {

    // `data`, drawn on a quad that fills the frame, read back at the middle of every texel.
    // Rows of the buffer run up the picture, as they do for any texture.
    std::vector<unsigned char> drawn(const std::shared_ptr<Texture>& texture, int w, int h) {

        texture->generateMipmaps = false;
        texture->minFilter = Filter::Nearest;
        texture->magFilter = Filter::Nearest;

        auto material = MeshBasicMaterial::create();
        material->map = texture;

        auto scene = Scene::create();
        scene->background = Color(0, 0, 0);
        scene->add(Mesh::create(PlaneGeometry::create(2, 2), material));

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
        camera->position.z = 1;

        GLRenderer renderer(glCanvas());
        renderer.outputColorSpace = ColorSpace::NoColorSpace;
        renderer.toneMapping = ToneMapping::None;
        renderer.setClearColor(Color(0, 0, 0));
        renderer.render(*scene, *camera);
        const auto frame = renderer.readRGBPixels();

        std::vector<unsigned char> texels;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int px = (2 * x + 1) * RT_WIDTH / (2 * w);
                const int py = (2 * y + 1) * RT_HEIGHT / (2 * h);
                const size_t i = (static_cast<size_t>(py) * RT_WIDTH + px) * 3;
                texels.insert(texels.end(), {frame[i], frame[i + 1], frame[i + 2]});
            }
        }
        return texels;
    }

    int differing(const std::vector<unsigned char>& got, const std::vector<unsigned char>& expected) {

        REQUIRE(got.size() == expected.size());
        int wrong = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (std::abs(int(got[i]) - int(expected[i])) > 2) ++wrong;
        }
        return wrong;
    }

}// namespace

TEST_CASE("a hand-built RGB texture with a 9-byte row uploads as it was built") {

    constexpr int N = 3;

    std::vector<unsigned char> data;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            data.insert(data.end(), {static_cast<unsigned char>(30 + 90 * x),
                                     static_cast<unsigned char>(30 + 90 * y),
                                     static_cast<unsigned char>(240 - 40 * (x + y))});
        }
    }

    auto tex = Texture::create(Image(std::vector<unsigned char>(data), N, N));
    tex->format = Format::RGB;
    REQUIRE(tex->unpackAlignment == 4);

    const auto texels = drawn(tex, N, N);

    const int wrong = differing(texels, data);
    INFO("channels differing from the buffer: " << wrong << " / " << data.size());
    CHECK(wrong == 0);
}

TEST_CASE("a hand-built single-channel texture with a 5-byte row uploads as it was built") {

    constexpr int W = 5, H = 3;

    std::vector<unsigned char> data;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            data.push_back(static_cast<unsigned char>(15 + 35 * x + 40 * y));
        }
    }

    auto tex = Texture::create(Image(std::vector<unsigned char>(data), W, H));
    tex->format = Format::Red;
    REQUIRE(tex->unpackAlignment == 4);

    const auto texels = drawn(tex, W, H);

    // A red-only texture reads (r, 0, 0): the red of every texel is the byte that was put in.
    int wrong = 0;
    for (size_t i = 0; i < data.size(); ++i) {
        if (std::abs(int(texels[i * 3]) - int(data[i])) > 2) ++wrong;
    }
    INFO("texels differing from the buffer: " << wrong << " / " << data.size());
    CHECK(wrong == 0);
}
