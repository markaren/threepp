// Shader source is made of numbers, and a host that switches LC_NUMERIC to a comma-decimal
// locale (a Norwegian or German desktop, Qt on Linux calling setlocale) changes how
// std::to_string writes a float: 0.5 becomes "0,500000". Written into a #define, that is
// `#define ALPHATEST 0,500000`, a shader that does not compile, and a mesh that is not drawn.
//
// The C++ stream locale is not what setlocale changes, so the renderer has to format these
// numbers itself rather than trust the C one. The test runs the renderer under a comma-decimal
// LC_NUMERIC; where the machine has none, it is skipped.
//
// The VSM blur's sample rates are written the same way, and are not drawn here on purpose:
// `i += 0,250000` is a loop that never advances, which is a hung GPU, not a failed check.

#include "gl_test_helpers.hpp"

#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/postprocessing/postprocessing.hpp"
#include "threepp/utils/Log.hpp"

#include <clocale>
#include <string>
#include <vector>

using namespace gltest;

namespace {

    // LC_NUMERIC switched to a comma-decimal locale for as long as this lives, and put back
    // after, also when a check throws.
    class CommaDecimalLocale {

    public:
        CommaDecimalLocale() {
            if (const char* current = std::setlocale(LC_NUMERIC, nullptr)) previous_ = current;

            for (const char* name : {"de-DE", "de_DE.UTF-8", "de_DE.utf8", "de_DE", "German_Germany.1252",
                                     "nb-NO", "nb_NO.UTF-8", "nb_NO.utf8", "nb_NO", "Norwegian_Norway.1252",
                                     "fr-FR", "fr_FR.UTF-8", "fr_FR.utf8", "fr_FR", "French_France.1252"}) {
                if (std::setlocale(LC_NUMERIC, name) && decimalPointIsComma()) {
                    active_ = true;
                    return;
                }
            }
            std::setlocale(LC_NUMERIC, previous_.c_str());
        }

        CommaDecimalLocale(const CommaDecimalLocale&) = delete;
        CommaDecimalLocale& operator=(const CommaDecimalLocale&) = delete;

        ~CommaDecimalLocale() { std::setlocale(LC_NUMERIC, previous_.c_str()); }

        [[nodiscard]] bool active() const { return active_; }

    private:
        static bool decimalPointIsComma() {
            const auto* conv = std::localeconv();
            return conv && conv->decimal_point && conv->decimal_point[0] == ',';
        }

        std::string previous_ = "C";
        bool active_ = false;
    };

    // The shader errors the renderer logs while this lives.
    struct ProgramErrors {

        std::vector<std::string> messages;

        ProgramErrors() {
            log::setSink([this](const log::Record& record) {
                if (record.level >= log::Level::Error) messages.emplace_back(record.message);
            });
        }

        ProgramErrors(const ProgramErrors&) = delete;
        ProgramErrors& operator=(const ProgramErrors&) = delete;

        ~ProgramErrors() { log::setSink({}); }
    };

    // The process-wide state a renderer builds the first time one exists (capabilities, the
    // shader library) is read in the C locale, as it is in any program that sets its locale
    // after start-up. Only what the tests below do is done under the comma.
    void warmUp() {
        GLRenderer renderer(glCanvas());
        auto scene = Scene::create();
        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
        renderer.render(*scene, *camera);
    }

    // A red quad filling the view, `alphaTest` 0.5, drawn once.
    std::vector<unsigned char> drawAlphaTested(float opacity) {

        auto scene = Scene::create();
        scene->background = Color(0, 0, 0);

        auto material = MeshBasicMaterial::create();
        material->color = Color(1, 0, 0);
        material->alphaTest = 0.5f;
        material->opacity = opacity;
        scene->add(Mesh::create(PlaneGeometry::create(2, 2), material));

        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
        camera->position.z = 1;

        GLRenderer renderer(glCanvas());
        renderer.outputColorSpace = ColorSpace::NoColorSpace;
        renderer.toneMapping = ToneMapping::None;
        renderer.setClearColor(Color(0, 0, 0));
        renderer.render(*scene, *camera);
        return renderer.readRGBPixels();
    }

}// namespace

TEST_CASE("GL: alphaTest reaches the shader as a number under a comma-decimal locale", "[locale]") {

    warmUp();

    CommaDecimalLocale locale;
    if (!locale.active()) SKIP("no comma-decimal locale is installed");

    ProgramErrors errors;

    // Above the threshold: drawn. Below it: cut out, and the frame is the clear colour.
    const auto drawn = drawAlphaTested(0.75f);
    const auto cutOut = drawAlphaTested(0.25f);

    INFO("the first error the renderer logged: " << (errors.messages.empty() ? std::string("none") : errors.messages.front()));
    CHECK(errors.messages.empty());
    CHECK(allPixelsMatch(drawn, 255, 0, 0, 2));
    CHECK(allPixelsMatch(cutOut, 0, 0, 0, 2));
}

TEST_CASE("GL: the smooth bloom kernel reaches the shader as a number under a comma-decimal locale", "[locale]") {

    warmUp();

    CommaDecimalLocale locale;
    if (!locale.active()) SKIP("no comma-decimal locale is installed");

    ProgramErrors errors;

    // Its blur's sigma is a fraction (2/3 of the kernel radius), written as a #define.
    auto scene = Scene::create();
    scene->background = Color(0, 0, 0);
    scene->add(Mesh::create(PlaneGeometry::create(0.5f, 0.5f), MeshBasicMaterial::create()));
    auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10);
    camera->position.z = 1;

    GLRenderer renderer(glCanvas());
    renderer.setClearColor(Color(0, 0, 0));
    EffectComposer composer(renderer);
    composer.addPass(std::make_shared<RenderPass>(*scene, *camera));
    auto bloom = std::make_shared<UnrealBloomPass>(Vector2(RT_WIDTH, RT_HEIGHT), 3.f, 0.5f, 0.2f);
    bloom->setSmoothKernel(true);
    composer.addPass(bloom);
    composer.render();

    INFO("the first error the renderer logged: " << (errors.messages.empty() ? std::string("none") : errors.messages.front()));
    CHECK(errors.messages.empty());
}
