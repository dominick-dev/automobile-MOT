#pragma once

#include "rt/configs.hpp"
#include "rt/types.hpp"

namespace rt
{

[[nodiscard]]
SeqFrame classify_motion(SeqFrame seq_frame, const MotionConfig& cfg);

} // namespace rt
