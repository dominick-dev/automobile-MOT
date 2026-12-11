#pragma once

#include "rt/configs.hpp"

#include <filesystem>

namespace rt
{

[[nodiscard]]
PipelineConfig load_cfg(const std::filesystem::path& config_path);

}
