// Config (de)serialisation for the procedural terrain generator. The noise /
// erosion / bake logic is header-only (TerrainGenerator.hpp); only the JSON
// round-trip lives here so the public header doesn't pull in nlohmann (which is
// a PRIVATE threepp dependency) — consumers just see the declared free functions.

#include "threepp/extras/terrain/TerrainGenerator.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace threepp::terrain {

    void applyPreset(int preset, TerrainParams& p) {
        // A preset is the whole landscape; the seed and the grid resolution stay.
        const unsigned int seed = p.seed;
        const int resolution = p.resolution;
        p = TerrainParams{};
        p.seed = seed;
        p.resolution = resolution;
        p.erosion = ErosionType::Both;
        // what the four share
        p.octaves = 5; p.warp = 0.4f; p.ridgeSharpness = 0.5f; p.heightExponent = 1.f;
        p.snowSlope = 47.5f; p.turfSlope = 38.f; p.screeSlope = 41.f;
        p.rockColor = {0.32f, 0.31f, 0.30f}; p.rockBandColor = {0.455f, 0.437f, 0.41f};
        p.screeColor = {0.484f, 0.464f, 0.43f}; p.grassColor = {0.30f, 0.322f, 0.181f};
        p.snowColor = {0.906f, 0.92f, 0.945f};

        switch (preset) {
            case 0:// Alpine — long snow-capped ranges round a valley
                p.noiseType = NoiseType::Ranges;
                p.worldSize = 24000.f; p.featureScale = 2700.f; p.amplitude = 2300.f;
                p.snowLine = 0.5f; p.forestLine = 0.29f; p.turfLine = 0.54f;
                break;
            case 1:// Rolling Hills — old, rounded country with shallow valleys
                p.noiseType = NoiseType::fBm;
                p.worldSize = 6000.f; p.featureScale = 1500.f; p.amplitude = 700.f;
                p.octaves = 4; p.warp = 0.25f; p.heightExponent = 1.5f;
                p.riverStrength = 0.5f; p.erosionAge = 20; p.carve = 1.f;
                p.soilCreep = 1.f; p.valleyFill = 0.6f;
                p.talusAngle = 28.f; p.cliffAmount = 0.f;
                p.snowLine = 2.f; p.forestLine = 0.9f; p.forestCover = 0.45f; p.turfLine = 2.f; p.turfSlope = 42.f;
                p.grassColor = {0.30f, 0.37f, 0.17f}; p.dryColor = {0.50f, 0.46f, 0.25f};
                p.forestColor = {0.13f, 0.21f, 0.12f};
                break;
            case 2:// Desert Mesa — flat-lying red beds, cliffs and talus over a sand floor
                p.noiseType = NoiseType::Mesas;
                p.worldSize = 12000.f; p.featureScale = 3200.f; p.amplitude = 650.f;
                p.warp = 0.5f;
                p.riverStrength = 0.06f; p.erosionAge = 10; p.carve = 1.f;
                p.talusAngle = 52.f; p.cliffAngle = 85.f; p.cliffFloor = 0.f;
                p.strataThickness = 0.17f; p.strataTilt = 0.1f;
                p.snowLine = 2.f; p.forestLine = 0.f; p.turfLine = 2.f; p.turfSlope = 20.f; p.screeSlope = 38.f;
                p.rockColor = {0.55f, 0.30f, 0.20f}; p.rockBandColor = {0.74f, 0.52f, 0.36f};
                p.stainColor = {0.45f, 0.22f, 0.15f}; p.screeColor = {0.68f, 0.47f, 0.32f};
                p.grassColor = {0.74f, 0.57f, 0.40f}; p.dryColor = {0.80f, 0.66f, 0.48f};
                p.gravelColor = {0.78f, 0.64f, 0.48f};
                break;
            case 3:// Volcanic — one stratovolcano, gullied, with a crater and a snow cap
                p.noiseType = NoiseType::fBm;
                p.worldSize = 14000.f; p.featureScale = 3000.f; p.amplitude = 2200.f;
                p.heightExponent = 0.3f; p.falloff = Falloff::Cone; p.falloffStart = 0.27f;
                p.riverStrength = 0.6f; p.erosionAge = 35; p.carve = 1.f; p.valleyFill = 0.5f;
                p.talusAngle = 35.f; p.cliffAngle = 46.f; p.cliffAmount = 0.5f; p.cliffFloor = 0.3f;
                p.strataThickness = 0.09f; p.strataTilt = 0.3f;
                p.snowLine = 0.54f; p.forestLine = 0.22f; p.turfLine = 0.36f;
                p.rockColor = {0.22f, 0.19f, 0.18f}; p.rockBandColor = {0.33f, 0.26f, 0.22f};
                p.stainColor = {0.40f, 0.24f, 0.18f}; p.screeColor = {0.30f, 0.27f, 0.25f};
                p.gravelColor = {0.28f, 0.26f, 0.25f}; p.forestColor = {0.12f, 0.18f, 0.12f};
                break;
            default: break;
        }
    }

    std::string toJson(const TerrainParams& p) {
        nlohmann::json j;
        j["format"] = "threepp-terrain-1";
        j["seed"] = p.seed;
        j["worldSize"] = p.worldSize;
        j["resolution"] = p.resolution;
        j["noiseType"] = static_cast<int>(p.noiseType);
        j["featureScale"] = p.featureScale;
        j["octaves"] = p.octaves;
        j["lacunarity"] = p.lacunarity;
        j["gain"] = p.gain;
        j["amplitude"] = p.amplitude;
        j["warp"] = p.warp;
        j["ridgeSharpness"] = p.ridgeSharpness;
        j["heightExponent"] = p.heightExponent;
        j["terraces"] = p.terraces;
        j["falloff"] = static_cast<int>(p.falloff);
        j["falloffStart"] = p.falloffStart;
        j["erosion"] = static_cast<int>(p.erosion);
        j["riverStrength"] = p.riverStrength;
        j["erosionAge"] = p.erosionAge;
        j["carve"] = p.carve;
        j["soilCreep"] = p.soilCreep;
        j["valleyFill"] = p.valleyFill;
        j["talusAngle"] = p.talusAngle;
        j["cliffAngle"] = p.cliffAngle;
        j["cliffAmount"] = p.cliffAmount;
        j["cliffFloor"] = p.cliffFloor;
        j["strataThickness"] = p.strataThickness;
        j["strataTilt"] = p.strataTilt;
        j["snowLine"] = p.snowLine;
        j["snowNoiseAmp"] = p.snowNoiseAmp;
        j["snowSlope"] = p.snowSlope;
        j["forestLine"] = p.forestLine;
        j["forestCover"] = p.forestCover;
        j["turfLine"] = p.turfLine;
        j["turfSlope"] = p.turfSlope;
        j["screeSlope"] = p.screeSlope;
        j["aoStrength"] = p.aoStrength;
        j["aoMax"] = p.aoMax;
        j["rockColor"] = p.rockColor;
        j["rockBandColor"] = p.rockBandColor;
        j["stainColor"] = p.stainColor;
        j["screeColor"] = p.screeColor;
        j["grassColor"] = p.grassColor;
        j["dryColor"] = p.dryColor;
        j["forestColor"] = p.forestColor;
        j["gravelColor"] = p.gravelColor;
        j["snowColor"] = p.snowColor;
        // JSON has no infinity and dump() writes it as null; the largest float means
        // the same to every parameter.
        for (auto& v : j) {
            if (v.is_number_float() && std::isinf(v.get<double>()))
                v = std::copysign(static_cast<double>(std::numeric_limits<float>::max()), v.get<double>());
        }
        return j.dump(2);
    }

    bool fromJson(const std::string& json, TerrainParams& out) try {
        const auto j = nlohmann::json::parse(json, nullptr, false);
        if (j.is_discarded() || !j.is_object()) return false;

        TerrainParams p = out;
        // value(key, default) keeps the current field if the key is absent, so
        // older/partial configs load cleanly.
        p.seed = j.value("seed", p.seed);
        p.worldSize = j.value("worldSize", p.worldSize);
        p.resolution = j.value("resolution", p.resolution);
        p.noiseType = static_cast<NoiseType>(j.value("noiseType", static_cast<int>(p.noiseType)));
        p.featureScale = j.value("featureScale", p.featureScale);
        p.octaves = j.value("octaves", p.octaves);
        p.lacunarity = j.value("lacunarity", p.lacunarity);
        p.gain = j.value("gain", p.gain);
        p.amplitude = j.value("amplitude", p.amplitude);
        p.warp = j.value("warp", p.warp);
        p.ridgeSharpness = j.value("ridgeSharpness", p.ridgeSharpness);
        p.heightExponent = j.value("heightExponent", p.heightExponent);
        p.terraces = j.value("terraces", p.terraces);
        p.falloff = static_cast<Falloff>(j.value("falloff", static_cast<int>(p.falloff)));
        p.falloffStart = j.value("falloffStart", p.falloffStart);
        p.erosion = static_cast<ErosionType>(j.value("erosion", static_cast<int>(p.erosion)));
        p.riverStrength = j.value("riverStrength", p.riverStrength);
        p.erosionAge = j.value("erosionAge", p.erosionAge);
        p.carve = j.value("carve", p.carve);
        p.soilCreep = j.value("soilCreep", p.soilCreep);
        p.valleyFill = j.value("valleyFill", p.valleyFill);
        p.talusAngle = j.value("talusAngle", p.talusAngle);
        p.cliffAngle = j.value("cliffAngle", p.cliffAngle);
        p.cliffAmount = j.value("cliffAmount", p.cliffAmount);
        p.cliffFloor = j.value("cliffFloor", p.cliffFloor);
        p.strataThickness = j.value("strataThickness", p.strataThickness);
        p.strataTilt = j.value("strataTilt", p.strataTilt);
        p.snowLine = j.value("snowLine", p.snowLine);
        p.snowNoiseAmp = j.value("snowNoiseAmp", p.snowNoiseAmp);
        p.snowSlope = j.value("snowSlope", p.snowSlope);
        p.forestLine = j.value("forestLine", p.forestLine);
        p.forestCover = j.value("forestCover", p.forestCover);
        p.turfLine = j.value("turfLine", p.turfLine);
        p.turfSlope = j.value("turfSlope", p.turfSlope);
        p.screeSlope = j.value("screeSlope", p.screeSlope);
        p.aoStrength = j.value("aoStrength", p.aoStrength);
        p.aoMax = j.value("aoMax", p.aoMax);
        p.rockColor = j.value("rockColor", p.rockColor);
        p.rockBandColor = j.value("rockBandColor", p.rockBandColor);
        p.stainColor = j.value("stainColor", p.stainColor);
        p.screeColor = j.value("screeColor", p.screeColor);
        p.grassColor = j.value("grassColor", p.grassColor);
        p.dryColor = j.value("dryColor", p.dryColor);
        p.forestColor = j.value("forestColor", p.forestColor);
        p.gravelColor = j.value("gravelColor", p.gravelColor);
        p.snowColor = j.value("snowColor", p.snowColor);
        out = p;
        return true;
    } catch (const nlohmann::json::exception&) {
        return false;// a key of the wrong type: `out` keeps what it had
    }

    bool saveConfig(const std::string& filePath, const TerrainParams& p) {
        const std::filesystem::path path(filePath);
        if (path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        std::ofstream f(path);
        if (!f) return false;
        f << toJson(p);
        return f.good();
    }

    bool loadConfig(const std::string& filePath, TerrainParams& p) {
        std::ifstream f(filePath);
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        return fromJson(ss.str(), p);
    }

}// namespace threepp::terrain
