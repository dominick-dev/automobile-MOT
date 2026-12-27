// Config loader: reads the pipeline's tuning values from a JSON file into PipelineConfig. Every
// section and value is required, must be a number in range, and unknown keys are rejected.

#include "rt/io/config_loader.hpp"
#include "rt/configs.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

// pass as the max when a value has no upper limit
constexpr double kNoMaxDouble = std::numeric_limits<double>::infinity();
constexpr std::size_t kNoMaxInteger = std::numeric_limits<std::size_t>::max();

constexpr std::string_view kMotionSection = "MotionConfig";
constexpr std::string_view kClusterSection = "ClusterConfig";
constexpr std::string_view kTrackerSection = "TrackerConfig";

/* generic helpers */

// opens and parses the file, rethrowing nlohmann's parse_error with the path attached
[[nodiscard]]
nlohmann::json read_json(const std::filesystem::path& path)
{
    std::ifstream in(path);

    if (!in.is_open())
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader could not open config file at: {}", path.string()));
    }

    try
    {
        return nlohmann::json::parse(in);
    }
    catch (const nlohmann::json::parse_error& e)
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader could not parse {}: {}", path.string(), e.what()));
    }
}

// throws if obj has a key that isn't in allowed, where names obj in the error message
void reject_unknown_keys(const nlohmann::json& obj, std::string_view where,
                         std::initializer_list<std::string_view> allowed)
{
    for (const auto& [key, val] : obj.items())
    {
        if (std::ranges::find(allowed, key) == allowed.end())
        {
            throw std::runtime_error(
                std::format("ERROR: config_loader encountered unknown key in {}: {}", where, key));
        }
    }
}

// returns data[name] and throws if it's missing or isn't an object
[[nodiscard]]
const nlohmann::json& get_section(const nlohmann::json& data, std::string_view name)
{
    if (!data.contains(name))
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader missing required section: {}", name));
    }

    const nlohmann::json& section = data.at(name);

    if (!section.is_object())
    {
        throw std::runtime_error(std::format(
            "ERROR: config_loader expected {} to be an object, got: {}", name, section.dump()));
    }
    return section;
}

// returns val as a double, throws if it isn't a JSON number
[[nodiscard]]
double read_number_double(std::string_view key, const nlohmann::json& val)
{
    if (!val.is_number())
    {
        throw std::runtime_error(std::format(
            "ERROR: config_loader encountered wrong type for {}. Expected double, found {}", key,
            val.type_name()));
    }
    return val.get<double>();
}

// returns val as an size_t, throws if it is non-negative
[[nodiscard]]
std::size_t read_number_integer(std::string_view key, const nlohmann::json& val)
{
    if (!val.is_number_unsigned())
    {
        throw std::runtime_error(std::format("ERROR: config_loader encountered wrong type for {}. "
                                             "Expected non-negative integer, found {}",
                                             key, val.type_name()));
    }
    return val.get<std::size_t>();
}

// throws unless min <= v <= max
void validate_range(std::string_view key, double v, double min, double max)
{
    if (v < min || v > max)
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader out of range parameter: {}={}, must be in [{}, {}]",
                        key, v, min, max));
    }
}

// throws unless min <= v <= max
void validate_range(std::string_view key, std::size_t v, std::size_t min, std::size_t max)
{
    if (v < min || v > max)
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader out of range parameter: {}={}, must be in [{}, {}]",
                        key, v, min, max));
    }
}

// returns section[key] as a double, it must exist, be a number, and be in [min, max]
[[nodiscard]]
double read_double(const nlohmann::json& section, std::string_view section_name,
                   std::string_view key, double min, double max)
{
    const std::string name = std::format("{}.{}", section_name, key);

    if (!section.contains(key))
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader missing required config: {}", name));
    }

    const double v = read_number_double(name, section.at(key));
    validate_range(name, v, min, max);
    return v;
}

// returns section[key] as an std::size_t, it must exist, be a whole number, and be in [min, max]
[[nodiscard]]
std::size_t read_integer(const nlohmann::json& section, std::string_view section_name,
                         std::string_view key, std::size_t min, std::size_t max)
{
    const std::string name = std::format("{}.{}", section_name, key);

    if (!section.contains(key))
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader missing required config: {}", name));
    }

    const std::size_t v = read_number_integer(name, section.at(key));
    validate_range(name, v, min, max);
    return v;
}

/* handler functions for each config section */

void handle_motion(const nlohmann::json& section, rt::MotionConfig& cfg)
{
    reject_unknown_keys(section, kMotionSection, {"min_moving_vr"});

    // m/s
    cfg.min_moving_vr = read_double(section, kMotionSection, "min_moving_vr", 0.0, kNoMaxDouble);
}

void handle_cluster(const nlohmann::json& section, rt::ClusterConfig& cfg)
{
    reject_unknown_keys(section, kClusterSection, {"eps_m", "min_pts"});

    // meters
    cfg.eps_m = read_double(section, kClusterSection, "eps_m", std::numeric_limits<double>::min(),
                            kNoMaxDouble);
    // # detections
    cfg.min_pts = read_integer(section, kClusterSection, "min_pts", 1, kNoMaxInteger);
}

void handle_tracker(const nlohmann::json& section, rt::TrackerConfig& cfg)
{
    reject_unknown_keys(section, kTrackerSection,
                        {
                            "sigma_accel",
                            "sigma_pos",
                            "sigma_vel_init",
                            "gate_threshold",
                            "sigma_doppler",
                            "doppler_gate",
                            "confirm_hits",
                            "confirm_window",
                            "misses_before_delete",
                        });

    // a zero sigma makes a covariance singular, so each must be strictly positive
    constexpr double kMinSigma = std::numeric_limits<double>::min();

    // m/s^2
    cfg.sigma_accel = read_double(section, kTrackerSection, "sigma_accel", kMinSigma, kNoMaxDouble);
    // meters
    cfg.sigma_pos = read_double(section, kTrackerSection, "sigma_pos", kMinSigma, kNoMaxDouble);
    // m/s
    cfg.sigma_vel_init =
        read_double(section, kTrackerSection, "sigma_vel_init", kMinSigma, kNoMaxDouble);
    // squared standard deviations
    cfg.gate_threshold =
        read_double(section, kTrackerSection, "gate_threshold", kMinSigma, kNoMaxDouble);
    // m/s
    cfg.sigma_doppler =
        read_double(section, kTrackerSection, "sigma_doppler", kMinSigma, kNoMaxDouble);
    // squared standard deviations
    cfg.doppler_gate =
        read_double(section, kTrackerSection, "doppler_gate", kMinSigma, kNoMaxDouble);
    // count
    cfg.confirm_hits = read_integer(section, kTrackerSection, "confirm_hits", 1, kNoMaxInteger);
    // count
    cfg.confirm_window = read_integer(section, kTrackerSection, "confirm_window", 1, kNoMaxInteger);
    // count
    cfg.misses_before_delete =
        read_integer(section, kTrackerSection, "misses_before_delete", 1, kNoMaxInteger);

    if (cfg.confirm_hits > cfg.confirm_window)
    {
        throw std::runtime_error(
            std::format("ERROR: config_loader encountered confirm_hits ({}) > confirm_window ({})",
                        cfg.confirm_hits, cfg.confirm_window));
    }
}

} // namespace

namespace rt
{

PipelineConfig load_cfg(const std::filesystem::path& config_path)
{
    const nlohmann::json data = read_json(config_path);

    if (!data.is_object())
    {
        throw std::runtime_error(std::format(
            "ERROR: config_loader expected a JSON object at the top of {}", config_path.string()));
    }

    // add new sections to list
    reject_unknown_keys(data, "config file", {kMotionSection, kClusterSection, kTrackerSection});

    PipelineConfig cfg;

    // add handle_ for each new section
    handle_motion(get_section(data, kMotionSection), cfg.motion_cfg);
    handle_cluster(get_section(data, kClusterSection), cfg.cluster_cfg);
    handle_tracker(get_section(data, kTrackerSection), cfg.tracker_cfg);

    return cfg;
}

} // namespace rt
