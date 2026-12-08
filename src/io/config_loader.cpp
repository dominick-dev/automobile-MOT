#include "rt/io/config_loader.hpp"
#include "rt/configs.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace
{

constexpr std::array<std::string_view, 1> stages = {"MotionConfig"};
constexpr std::array<std::string_view, 2> motion_members = {"min_moving_vr", "test_string"};

} // namespace

namespace rt
{

PipelineConfig load_cfg(const std::filesystem::path& config_path)
{
    std::ifstream i(config_path);

    // - the file is missing or can't be read;
    if (!i.is_open())
    {
        throw std::runtime_error("ERROR: config_loader could not open config file at: " +
                                 config_path.string());
    }

    // - the JSON is malformed;
    // - a value has the wrong type, such as a string where a number belongs;
    // - a value is out of range: the threshold must be at least 0. JSON can't represent NaN, so
    // there's no NaN check to write.

    nlohmann::json data;

    i >> data;

    PipelineConfig cfg;

    // iterate through each parent config element (ex. MotionConfig)
    for (const auto& [stage, configs] : data.items())
    {
        std::cout << "stage: " << stage << ", configs: " << configs << "\n";

        // check if stage exists, throw if not
        if (std::ranges::find(stages, stage) == stages.end())
        {
            throw std::runtime_error("ERROR: config_loader encountered invalid stage: " + stage);
        }

        if (stage == "MotionConfig")
        {
            // iterate through configs for this stage
            for (auto it = configs.begin(); it != configs.end(); it++)
            {
                // check if curr config exists
                if (std::ranges::find(motion_members, it.key()) != motion_members.end())
                {
                    // place
                    if (it.key() == "min_moving_vr")
                    {
                        if (std::is_same_v<decltype(it.value()), double>)
                        {
                            cfg.motion_cfg.min_moving_vr = it.value();
                        }
                        else
                        {
                            throw std::runtime_error(
                                "ERROR: config_loader encountered wrong type for " + it.key() +
                                ". Expected double, found " + typeid(it.value()).name());
                        }
                    }
                    else
                    {
                        throw std::runtime_error(
                            "ERROR: config_loader encountered invalid config value. config:  " +
                            it.key());
                    }
                }
                else
                {
                    throw std::runtime_error("ERROR: config_loader encountered invaid config: " +
                                             it.key());
                }
            }
        }
    }
    return cfg;
}

} // namespace rt
