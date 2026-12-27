// Command-line entry point: runs a RadarScenes sequence and can save its tracks to a file
// Usage: run <sequence> <config> [output.csv]

#include "rt/configs.hpp"
#include "rt/io/config_loader.hpp"
#include "rt/io/loader.hpp"
#include "rt/io/track_writer.hpp"
#include "rt/pipeline.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <string>

namespace fs = std::filesystem;

namespace
{

constexpr const char* kSensorsPath = "data/RadarScenes/data/sensors.json";
constexpr const char* kConfigDirPath = "config/";

constexpr const char* kDataDirEnv = "RT_DATA_DIR";

// Resolves a sequence arg to a directory
// Returns std::nullptr if neither form names an existing directory
std::optional<fs::path> resolve_seq(const std::string& arg)
{
    if (fs::is_directory(arg))
    {
        return fs::path(arg);
    }

    if (const char* root = std::getenv(kDataDirEnv))
    {
        fs::path candidate = fs::path(root) / arg;
        if (fs::is_directory(candidate))
        {
            return candidate;
        }
    }

    return std::nullopt;
}

// Resolves a config arg to a json file, either by path or name
// Returns std::nullopt if neither form names an existing directory
std::optional<fs::path> resolve_config(const std::string& arg)
{
    // arg is path to json
    if (fs::path direct(arg); fs::is_regular_file(direct))
    {
        return direct;
    }

    // arg is named json
    if (fs::path named = fs::path(kConfigDirPath) / (arg + ".json"); fs::is_regular_file(named))
    {
        return named;
    }

    return std::nullopt;
}

int run(int argc, char** argv)
{
    // arg check
    if (argc < 3)
    {
        std::cerr << "usage: run <sequence> <config> [output.csv]\n"
                     " <sequence> is a sequence directory, or a name like sequence_1\n"
                     "looked up under $RT_DATA_DIR\n"
                     " <config> is a specific json file\n"
                     " [output.csv] is where to save the tracks, optional\n";

        return 1;
    }

    // validate sequence
    const auto seq_path = resolve_seq(argv[1]);

    if (!seq_path)
    {
        std::cerr << "sequence not found: " << argv[1] << "\n";

        if (std::getenv(kDataDirEnv) == nullptr)
        {
            std::cerr << "hint: RT_DATA_DIR is not yet set!\n";
        }

        return 1;
    }

    // look for h5 file given sequence
    const fs::path h5_path = *seq_path / "radar_data.h5";

    if (!fs::exists(h5_path))
    {
        std::cerr << "missing " << h5_path << "\n";

        return 1;
    }

    const fs::path sensors_path = kSensorsPath;

    if (!fs::exists(sensors_path))
    {
        std::cerr << "missing " << kSensorsPath << "\n";

        return 1;
    }

    // load configs in
    const auto config_path = resolve_config(argv[2]);

    if (!config_path.has_value())
    {
        std::cerr << "config json not found: " << argv[2] << "\n";

        return 1;
    }

    rt::PipelineConfig cfg{};
    try
    {
        cfg = rt::load_cfg(*config_path);
    }
    catch (const std::exception& e)
    {
        std::cerr << "error loading config: " << e.what() << "\n";

        return 1;
    }

    // load sensors.json into memory
    const auto sensors = rt::load_sensor_data(sensors_path);

    const rt::RunInfo info = rt::pipeline(h5_path, sensors, cfg);

    if (argc > 3)
    {
        std::ofstream out_file(argv[3]);

        if (!out_file)
        {
            std::cerr << "could not open output file: " << argv[3] << "\n";

            return 1;
        }

        rt::write_tracks(out_file, info.frames);
        out_file.close();

        if (!out_file)
        {
            std::cerr << "failed writing output file: " << argv[3] << "\n";
            return 1;
        }
    }

    std::set<std::int64_t> track_ids;
    for (const auto& frame : info.frames)
    {
        for (const auto& obj : frame.tracked_objs)
        {
            track_ids.insert(obj.obj_id);
        }
    }

    std::cout << "frames: " << info.frames.size() << "\n";
    std::cout << "dropped frames: " << info.dropped_frames << "\n";
    std::cout << "tracks: " << track_ids.size() << "\n";

    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& e)
    {
        std::cerr << "error: " << e.what() << "\n";
    }
    catch (...)
    {
        std::cerr << "error: unknown exception\n";
    }

    return 1;
}
