#pragma once

namespace rt
{

struct MotionConfig
{
    // A detection is moving if |vr_comp| is strictly above this, in m/s
    // non-finite values are dropped as well
    double min_moving_vr{};
};

struct PipelineConfig
{
    MotionConfig motion_cfg{};
};

} // namespace rt
