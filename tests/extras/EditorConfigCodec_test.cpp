// The text every editor Config's float fields travel as: codec::number writes it,
// codec::toFloat reads it. A Config is saved and loaded through this pair, so
// whatever it cannot carry is lost on every save, and whatever it accepts reaches
// the physics engine and the sensors unchecked.

#include <catch2/catch_test_macros.hpp>

#include "threepp/extras/editor/AnimationConfig.hpp"
#include "threepp/extras/editor/ArticulationConfig.hpp"
#include "threepp/extras/editor/ConveyorConfig.hpp"
#include "threepp/extras/editor/JointConfig.hpp"
#include "threepp/extras/editor/PhysicsConfig.hpp"
#include "threepp/extras/editor/SensorConfig.hpp"
#include "threepp/extras/editor/SplineConfig.hpp"
#include "threepp/extras/editor/VehicleConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include <bit>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

using namespace threepp::editor;

namespace {

    // The float `value` becomes after a save and a load. The fallback is a number
    // no test value equals, so a parse that failed cannot pass for one that worked.
    float afterSaveAndLoad(float value) {

        return codec::toFloat(codec::number(value), 4242.f);
    }

    bool sameBits(float a, float b) {

        return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
    }

    // `key=value` decoded through Config, and the bool field it is meant for.
    template<class Config>
    void checkBoolKey(const char* key, bool Config::*field) {

        const bool fallback = Config{}.*field;
        CAPTURE(key, fallback);

        const auto read = [&](const std::string& value) {
            const auto decoded = Config::decode(std::string(key) + "=" + value);
            REQUIRE(decoded.has_value());
            return (*decoded).*field;
        };

        // What the editor writes, and what a hand-edited file is likely to say.
        for (const char* yes : {"1", "true", "True"}) {
            CAPTURE(yes);
            CHECK(read(yes));
        }
        for (const char* no : {"0", "false", "False"}) {
            CAPTURE(no);
            CHECK_FALSE(read(no));
        }

        // Anything else is unreadable, and the field keeps its default.
        for (const char* junk : {"", "maybe", "yes", "2"}) {
            CAPTURE(junk);
            CHECK(read(junk) == fallback);
        }
    }

}// namespace


TEST_CASE("a float reads back from its own text exactly, small and large alike") {

    // The magnitudes a Config really holds: an encoder resolution (a 24-bit
    // encoder is 2*pi / 2^24, 3.7e-7 rad) and a gyro random walk are both below
    // what six decimals can write; a mass or a distance sits above.
    for (const float value : {3.7e-7f, 1e-7f, 1.9e-5f, 1.234e-5f, 2.5e-6f, 4e-5f, 0.1f, 0.3f, 1.5f,
                              123456.789f, 1e5f, 1e6f, 2.5e8f, 123456789.f, 999999940.f, 2e11f, -2.5e-3f,
                              -0.f, 0.f}) {
        CAPTURE(value, codec::number(value));
        CHECK(sameBits(afterSaveAndLoad(value), value));
    }
}

TEST_CASE("an encoder resolution is not saved as zero") {

    // Zero means "ideal" to the sensor, so rounding a real resolution to it
    // silently turns the encoder into a perfect one.
    SensorConfig config;
    config.type = SensorConfig::Type::Encoder;
    config.encoderResolution = 6.2831853f / 16777216.f;
    config.gyroRandomWalk = 1.94e-5f;
    config.accelRandomWalk = 2.5e-6f;

    const auto decoded = SensorConfig::decode(config.encode());
    REQUIRE(decoded.has_value());
    CHECK(decoded->encoderResolution == config.encoderResolution);
    CHECK(decoded->gyroRandomWalk == config.gyroRandomWalk);
    CHECK(decoded->accelRandomWalk == config.accelRandomWalk);
}

TEST_CASE("every finite float survives a save and a load") {

    // A spread of bit patterns across every binade, denormals included.
    std::uint32_t state = 0x9E3779B9u;
    int checked = 0;
    int failures = 0;
    float firstFailure = 0.f;
    std::string firstText;
    for (int i = 0; i < 200000; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        const float value = std::bit_cast<float>(state);
        if (!std::isfinite(value)) continue;

        ++checked;
        if (!sameBits(afterSaveAndLoad(value), value) && failures++ == 0) {
            firstFailure = value;
            firstText = codec::number(value);
        }
    }

    CAPTURE(firstFailure, firstText);
    CHECK(checked > 190000);
    CHECK(failures == 0);
}

TEST_CASE("the text is the shortest that reads back, and whole numbers carry no decimal point") {

    CHECK(codec::number(0.f) == "0");
    CHECK(codec::number(-0.f) == "-0");
    CHECK(codec::number(5.f) == "5");
    CHECK(codec::number(-3.f) == "-3");
    CHECK(codec::number(24.f) == "24");
    CHECK(codec::number(1000.f) == "1000");
    CHECK(codec::number(12345.f) == "12345");

    // A whole number keeps its plain digits however round it is: the editor has
    // always written 1e6 (Young's modulus, a drive's effort ceiling) as 1000000,
    // and a saved document must not change underneath its author.
    CHECK(codec::number(100000.f) == "100000");
    CHECK(codec::number(1e6f) == "1000000");
    CHECK(codec::number(-2e7f) == "-20000000");
    for (long long n = -16777216; n <= 16777216; n += 4099) {
        CAPTURE(n);
        CHECK(codec::number(static_cast<float>(n)) == std::to_string(n));
    }

    // Fractions take no more digits than they need: 0.1f is "0.1", not the
    // "0.100000001" that spelling out the float's exact value would give.
    CHECK(codec::number(0.1f) == "0.1");
    CHECK(codec::number(1.5f) == "1.5");
    CHECK(codec::number(0.25f) == "0.25");
    CHECK(codec::number(0.05f) == "0.05");
    CHECK(codec::number(-0.35f) == "-0.35");
    CHECK(codec::number(1.9e-5f) == "1.9e-05");
}

TEST_CASE("a value of any magnitude fits the text") {

    // At 1e26 and above, six decimals take more characters than the buffer held.
    const float limits[] = {1e25f, 1e26f, 1e30f, -1e30f, 3e38f,
                            std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
                            std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min(),
                            -std::numeric_limits<float>::denorm_min()};
    for (const float value : limits) {
        const auto text = codec::number(value);
        CAPTURE(value, text);
        CHECK(text.size() <= 16);
        CHECK(sameBits(afterSaveAndLoad(value), value));
    }

    CHECK(codec::number(1e30f) == "1e+30");
}

TEST_CASE("text that is not a finite number reads as the fallback") {

    // std::stof takes all of these; a NaN passes every std::max and std::clamp
    // that guards a field on its way to the physics engine.
    for (const char* text : {"nan", "NaN", "-nan", "nan(ind)", "inf", "-inf", "Inf", "infinity", "+inf",
                             "1e39", "-1e39"}) {
        CAPTURE(text);
        CHECK(codec::toFloat(text, 7.f) == 7.f);
    }

    for (const char* text : {"", " ", "abc", "-", "+", ".", "e5", "--1", "+-1", "x1.5"}) {
        CAPTURE(text);
        CHECK(codec::toFloat(text, 7.f) == 7.f);
    }
}

TEST_CASE("a hand-edited document with a non-finite value keeps the field's default") {

    const auto physics = PhysicsConfig::decode("body=dynamic;mass=nan;friction=inf;restitution=-inf;young=nan");
    REQUIRE(physics.has_value());
    CHECK(physics->mass == PhysicsConfig{}.mass);
    CHECK(physics->friction == PhysicsConfig{}.friction);
    CHECK(physics->restitution == PhysicsConfig{}.restitution);
    CHECK(physics->youngsModulus == PhysicsConfig{}.youngsModulus);

    const auto sensor = SensorConfig::decode("type=imu;gyrodensity=nan;rate=inf;near=-inf");
    REQUIRE(sensor.has_value());
    CHECK(sensor->gyroNoiseDensity == SensorConfig{}.gyroNoiseDensity);
    CHECK(sensor->rateHz == SensorConfig{}.rateHz);
    CHECK(sensor->nearPlane == SensorConfig{}.nearPlane);
}

TEST_CASE("ordinary numbers still read, as they always have") {

    CHECK(codec::toFloat("2.5", 0.f) == 2.5f);
    CHECK(codec::toFloat("-0.5", 0.f) == -0.5f);
    CHECK(codec::toFloat("5", 0.f) == 5.f);
    CHECK(codec::toFloat(".5", 0.f) == 0.5f);
    CHECK(codec::toFloat("1e3", 0.f) == 1000.f);
    CHECK(codec::toFloat("1.9e-05", 0.f) == 1.9e-5f);
    CHECK(codec::toFloat("1E+3", 0.f) == 1000.f);

    // A hand-edited file may carry a plus sign and a blank before the number.
    CHECK(codec::toFloat("+2.5", 0.f) == 2.5f);
    CHECK(codec::toFloat("  2.5", 0.f) == 2.5f);
    CHECK(codec::toFloat("\t-2.5", 0.f) == -2.5f);
    CHECK(std::signbit(codec::toFloat("-0", 1.f)));
}

TEST_CASE("the text does not follow the C locale") {

    // A host program that switched to a comma-decimal locale must change neither
    // what is written nor what is read.
    struct Restore {
        std::string saved;
        ~Restore() { std::setlocale(LC_NUMERIC, saved.c_str()); }
    };
    const char* current = std::setlocale(LC_NUMERIC, nullptr);
    Restore restore{current ? current : "C"};

    bool switched = false;
    for (const char* name : {"de-DE", "de_DE.UTF-8", "German_Germany.1252", "nb-NO", "nb_NO.UTF-8", "fr-FR", "fr_FR.UTF-8"}) {
        if (std::setlocale(LC_NUMERIC, name)) {
            switched = true;
            break;
        }
    }
    if (!switched) SKIP("no comma-decimal locale is installed");

    CHECK(codec::number(1.5f) == "1.5");
    CHECK(codec::number(1.9e-5f) == "1.9e-05");
    CHECK(codec::toFloat("1.5", 0.f) == 1.5f);
    CHECK(codec::toFloat("2.75", 0.f) == 2.75f);
}

TEST_CASE("every Config reads a boolean the same way") {

    // Three readers were in use: toBool, toInt != 0 (which read a hand-written
    // `trigger=true` as false), and a compare against "1" or "true" (which read
    // anything else as false, whatever the field's default). One reader now.
    checkBoolKey<PhysicsConfig>("trigger", &PhysicsConfig::trigger);
    checkBoolKey<PhysicsConfig>("selfcollision", &PhysicsConfig::selfCollision);
    checkBoolKey<ArticulationConfig>("fixedbase", &ArticulationConfig::fixedBase);
    checkBoolKey<ArticulationConfig>("selfcollision", &ArticulationConfig::selfCollision);
    checkBoolKey<JointConfig>("limited", &JointConfig::limited);
    checkBoolKey<JointConfig>("collide", &JointConfig::collide);
    checkBoolKey<VehicleConfig>("auto", &VehicleConfig::autoGeometry);
    checkBoolKey<SplineConfig>("closed", &SplineConfig::closed);
    checkBoolKey<AnimationConfig>("autoplay", &AnimationConfig::autoplay);
    checkBoolKey<AnimationConfig>("loop", &AnimationConfig::loop);
    checkBoolKey<ConveyorConfig>("reverse", &ConveyorConfig::reverse);
    checkBoolKey<ConveyorConfig>("smooth", &ConveyorConfig::smooth);
    checkBoolKey<ConveyorConfig>("separator", &ConveyorConfig::separator);
    checkBoolKey<ConveyorConfig>("frame", &ConveyorConfig::frame);
}
