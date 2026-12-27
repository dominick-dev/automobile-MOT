#pragma once

#include "rt/configs.hpp"

#include <Eigen/Dense>

namespace rt::kf
{

// a track's estimate at time t_s
struct State
{
    double t_s{};                               // time of estimate, seconds
    Eigen::Vector4d x{Eigen::Vector4d::Zero()}; // [px, py, vx, vy], m and m/s in seq frame
    Eigen::Matrix4d P{Eigen::Matrix4d::Zero()}; // uncertainty of x, m^2, m^2/s, (m/s)^2
};

// a cluster compared with a track's prediction
struct Innovation
{
    Eigen::Vector2d y{Eigen::Vector2d::Zero()}; // cluster minus prediction, m
    Eigen::Matrix2d S{Eigen::Matrix2d::Zero()}; // expected spread of y, m^2
};

// corrects s with a cluster's vr_comp, or returns it unchanged if vr is too far off to trust
// line_of_sight is a unit vector from the car to the cluster
[[nodiscard]]
State update_doppler(const State& s, double vr, const Eigen::Vector2d& line_of_sight,
                     const TrackerConfig& cfg);

// new track from its first cluster position z (m, seq frame) at time t_s
[[nodiscard]]
State init(const Eigen::Vector2d& z, double t_s, const TrackerConfig& cfg);

// moves s forward to t_s, throws if t_s is earlier than s.t_s
[[nodiscard]]
State predict(const State& s, double t_s, const TrackerConfig& cfg);

// compares z with s, predict s to z's time first
[[nodiscard]]
Innovation innovation(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg);

// squared distance in standard deviations, a 99% gate is 9.21 (chi-square, 2 degrees of freedom)
[[nodiscard]]
double gate_distance(const Innovation& innov);

// corrects s with z, predict s to z's time first
[[nodiscard]]
State update(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg);

} // namespace rt::kf
