// Command-line entry point: scores the tracker against the ground truth
// Usage: eval <sequence directory, train or validation> <config>

#include "rt/eval/metrics.hpp"
#include "rt/eval/truth.hpp"
#include "rt/io/config_loader.hpp"
#include "rt/io/loader.hpp"
#include "rt/pipeline.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string_view>

namespace
{

constexpr const char* kSensorsPath = "data/RadarScenes/data/sensors.json";
constexpr const char* kSequencesPath = "data/RadarScenes/data/sequences.json";
constexpr const char* kDataDir = "data/RadarScenes/data/";

void print_scores(const rt::eval::Scores& scores)
{
    std::cout << "recall: " << rt::eval::recall(scores) << "\n";
    std::cout << "false_per_frame: " << rt::eval::false_per_frame(scores) << "\n";
    std::cout << "mean_error: " << rt::eval::mean_error(scores) << "\n";
    std::cout << "mean_frames_to_find: " << rt::eval::mean_frames_to_find(scores) << "\n";
    std::cout << "mota: " << rt::eval::mota(scores) << "\n";

    // the mistakes behind mota
    std::cout << "missed: " << scores.missed << "\n";
    std::cout << "false_live: " << scores.false_live << "\n";
    std::cout << "false_coasting: " << scores.false_coasting << "\n";
    std::cout << "id_switches: " << scores.id_switches << "\n";
}

// runs the tracker on one sequence, then scores what it output
rt::eval::Scores score_sequence(const std::filesystem::path& h5_path,
                                const rt::SensorArray& sensors, const rt::PipelineConfig& cfg)
{
    const auto info = rt::pipeline(h5_path, sensors, cfg);
    const auto truth = rt::eval::build_ground_truth(rt::eval::load_labels(h5_path));
    return rt::eval::score(info.frames, truth);
}

int eval(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "usage: eval <sequence> <config>\n"
                     "<sequence> is a sequence directory, \"train\" for every training sequence, "
                     "or \"validation\" for every validation sequence \n"
                     "<config> is a specific json file\n";

        return 1;
    }

    const auto cfg = rt::load_cfg(argv[2]);

    const auto sensors = rt::load_sensor_data(kSensorsPath);

    const std::string_view target = argv[1];

    // tune on train only, validation is for the final score
    if (target == "train" || target == "validation")
    {
        std::ifstream file(kSequencesPath);
        nlohmann::json data;

        file >> data;
        std::int64_t skipped = 0;

        rt::eval::Scores total{};

        for (const auto& [name, info] : data.at("sequences").items())
        {
            if (info.at("category") == target)
            {
                const auto h5_path = std::filesystem::path(kDataDir) / name / "radar_data.h5";

                if (!std::filesystem::exists(h5_path))
                {
                    skipped += 1;
                    continue;
                }

                total += score_sequence(h5_path, sensors, cfg);
            }
        }

        std::cout << "skipped: " << skipped << "\n";
        print_scores(total);

        return 0;
    }

    const std::filesystem::path h5_path = std::filesystem::path(argv[1]) / "radar_data.h5";
    if (!std::filesystem::exists(h5_path))
    {
        std::cerr << "missing " << h5_path << "\n";

        return 1;
    }

    const auto scores = score_sequence(h5_path, sensors, cfg);
    print_scores(scores);

    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return eval(argc, argv);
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
