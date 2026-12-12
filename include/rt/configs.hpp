#pragma once

#include <cstddef>

namespace rt
{

struct ClusterConfig
{
    // epsilon in meters, largest distance between two detections for them to count as neighbors
    double eps_m{};
    // num of detections within eps_m, counting itself, needed to be a core point
    std::size_t min_pts{};
};

struct MotionConfig
{
    // A detection is moving if |vr_comp| is strictly above this, in m/s
    // non-finite values are dropped as well
    double min_moving_vr{};
};

struct PipelineConfig
{
    MotionConfig motion_cfg{};
    ClusterConfig cluster_cfg{};
};

} // namespace rt
