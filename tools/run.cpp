// Command-line entry point: resolves a RadarScenes sequence and runs it through the pipeline
// Usage: run <sequence> <config>

#include "rt/cluster/clustering.hpp"
#include "rt/configs.hpp"
#include "rt/frame/frame_assembler.hpp"
#include "rt/geometry/geometry.hpp"
#include "rt/io/config_loader.hpp"
#include "rt/io/loader.hpp"
#include "rt/motion/motion_classification.hpp"
#include "rt/track/tracker.hpp"
#include "rt/types.hpp"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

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
    // TODO: extend this to also take an "-all" flag, processes all available sequences
    // arg check
    if (argc < 3)
    {
        std::cerr << "usage: run <sequence> <config>\n"
                     " <sequence> is a sequence directory, or a name like sequence_1\n"
                     "looked up under $RT_DATA_DIR\n"
                     " <config> is a specific json file\n";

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

    std::cout << "Read cfg is: " << std::to_string(cfg.cluster_cfg.min_pts) << "\n";

    // load sensors.json into memory
    const auto sensors = rt::load_sensor_data(sensors_path);
    std::cout << "sensors loaded!" << "\n";

    rt::RadarScenesSource source(h5_path);

    // init FrameAssembler
    rt::FrameAssembler assembler;

    // init tracker
    rt::Tracker tracker(cfg.tracker_cfg);

    // main loop, consume sensor messages one by one and process
    while (auto curr_msg = source.next())
    {
        assembler.push(std::move(*curr_msg));
        while (auto raw_frame = assembler.pop_ready())
        {
            rt::SeqFrame seq_frame = rt::process_geometry(*raw_frame, sensors);
            rt::SeqFrame mot_frame = rt::classify_motion(std::move(seq_frame), cfg.motion_cfg);
            rt::ClusterFrame clusters =
                rt::cluster_detections(std::move(mot_frame), cfg.cluster_cfg);
            rt::TrackFrame trk_frame = tracker.process(clusters);
            std::cout << "trk_frame: " << trk_frame.frame_idx << "\n";
        }
    }

    std::cout << "dropped frames: " << assembler.dropped_frames() << "\n";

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
