#pragma once

#include "rt/configs.hpp"
#include "rt/types.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace rt
{

// the tracker's output for one sequence
struct RunInfo
{
    std::vector<TrackFrame> frames;
    std::int64_t dropped_frames{};
};

// runs every stage on one sequence, from sensor messages to tracks. Shared by run and eval, so
// what gets scored is what actually runs
[[nodiscard]]
RunInfo pipeline(const std::filesystem::path& h5_path, const SensorArray& sensors,
                 const PipelineConfig& cfg);

} // namespace rt
