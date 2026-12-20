#pragma once

#include <cstddef>

namespace rt
{

struct TrackerConfig
{
    // standard deviation of the acceleration the model ignores (braking, turning), in m/s^2
    // larger means predictions are trusted less
    double sigma_accel{};
    // standard deviation of a cluster center's offset from the object's true position, in meters
    double sigma_pos{};
    // standard deviation of a new track's velocity, which starts at 0, in m/s
    // larger lets the first few measurements set the velocity faster
    double sigma_vel_init{};
};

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
    TrackerConfig tracker_cfg{};
};

} // namespace rt
