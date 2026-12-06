#pragma once

#include "rt/types.hpp"

namespace rt
{

// A detection is moving if |vr_comp| is strictly above this, in m/s
// non-finite values are dropped as well
inline constexpr double kMovingVrThreshold = 0.3;

[[nodiscard]]
SeqFrame classify_motion(SeqFrame seq_frame);

} // namespace rt
