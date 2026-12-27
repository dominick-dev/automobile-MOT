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
    // largest kf::gate_distance at which a track and cluster can be matched
    double gate_threshold{};
    // standard deviation of a cluster's radar speed, in m/s
    double sigma_doppler{};
    // a radar speed further off than this is ignored, in squared standard deviations (9 is 3 sigma)
    double doppler_gate{};
    // hits needed to qualify a new track
    std::size_t confirm_hits{};
    // frames to get them in
    std::size_t confirm_window{};
    // misses in a row before track is deleted
    std::size_t misses_before_delete{};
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
