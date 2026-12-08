#pragma once

#include "rt/configs.hpp"
#include <filesystem>

namespace rt
{

PipelineConfig load_cfg(const std::filesystem::path& config_path);

}
