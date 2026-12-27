// Kalman filter: tracks one object's position and velocity in the sequence frame, assuming it
// moves at constant velocity. Noise values come from docs/conventions.md, under "Tracking".

#include "rt/track/kalman_filter.hpp"
#include "rt/configs.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <format>
#include <stdexcept>

namespace
{

// H: picks the position out of the state, to compare with a cluster's position
[[nodiscard]]
Eigen::Matrix<double, 2, 4> get_measurement_matrix()
{
    Eigen::Matrix<double, 2, 4> H{Eigen::Matrix<double, 2, 4>::Zero()};
    H(0, 0) = H(1, 1) = 1.0;
    return H;
}

// R: noise in a cluster's position, the same in x and y
[[nodiscard]]
Eigen::Matrix2d get_measurement_noise(double sigma_pos)
{
    return Eigen::Matrix2d::Identity() * (sigma_pos * sigma_pos);
}

} // namespace

namespace rt::kf
{

// radar only sees speed along the line of sight, so motion across it is left alone
State update_doppler(const State& s, double vr, const Eigen::Vector2d& line_of_sight,
                     const TrackerConfig& cfg)
{
    // H: the part of the track's velocity that points along the line of sight
    const Eigen::RowVector4d H{0, 0, line_of_sight[0], line_of_sight[1]};
    const double R{cfg.sigma_doppler * cfg.sigma_doppler};
    const double y{vr - (H * s.x)};
    const double S{H * s.P * H.transpose() + R};

    // radar speeds are sometimes wildly wrong, skip these
    if ((y * y) / S > cfg.doppler_gate)
    {
        return s;
    }

    const Eigen::Vector4d K{s.P * H.transpose() / S};
    const Eigen::Matrix4d A{Eigen::Matrix4d::Identity() - (K * H)};
    return State{
        .t_s = s.t_s,
        .x = s.x + (K * y),
        .P = (A * s.P * A.transpose()) + (K * R * K.transpose()),
    };
}

// starts at the cluster's position with zero velocity, zero is only a guess so its sigma is large
State init(const Eigen::Vector2d& z, double t_s, const TrackerConfig& cfg)
{
    const Eigen::Vector4d diag_vals(cfg.sigma_pos * cfg.sigma_pos, cfg.sigma_pos * cfg.sigma_pos,
                                    cfg.sigma_vel_init * cfg.sigma_vel_init,
                                    cfg.sigma_vel_init * cfg.sigma_vel_init);

    return State{
        .t_s = t_s,
        .x = Eigen::Vector4d(z[0], z[1], 0, 0),
        .P = Eigen::Matrix4d(diag_vals.asDiagonal()),
    };
}

// moves the track forward to t_s and grows its uncertainty
State predict(const State& s, double t_s, const TrackerConfig& cfg)
{
    const double dt = t_s - s.t_s;

    if (dt < 0)
    {
        throw std::runtime_error(std::format(
            "ERROR: kalman_filter encountered backwards time jump: received {}, previous {}", t_s,
            s.t_s));
    }

    // F: position += velocity * dt, velocity stays the same
    Eigen::Matrix4d F(Eigen::Matrix4d::Identity());
    F(0, 2) = F(1, 3) = dt;

    // Q: uncertainty added by random acceleration over dt
    //   position variance             dt^4 / 4
    //   position-velocity covariance  dt^3 / 2
    //   velocity variance             dt^2
    // x uses indices 0 and 2, y uses 1 and 3
    Eigen::Matrix4d Q(Eigen::Matrix4d::Zero());
    const double pos_error_var = (cfg.sigma_accel * cfg.sigma_accel) * (std::pow(dt, 4) / 4.0);
    const double pos_vel_cov = (cfg.sigma_accel * cfg.sigma_accel) * (std::pow(dt, 3) / 2.0);
    const double vel_err_var = (cfg.sigma_accel * cfg.sigma_accel) * std::pow(dt, 2);

    Q(0, 0) = Q(1, 1) = pos_error_var;
    Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = pos_vel_cov;
    Q(2, 2) = Q(3, 3) = vel_err_var;

    return State{.t_s = t_s, .x = F * s.x, .P = F * s.P * F.transpose() + Q};
}

// y: how far the cluster is from the prediction
// S: how far it's expected to be, from the track's uncertainty plus the cluster's noise
Innovation innovation(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg)
{
    const Eigen::Matrix<double, 2, 4> H{get_measurement_matrix()};

    const Eigen::Matrix2d R{get_measurement_noise(cfg.sigma_pos)};

    return Innovation{.y = z - (H * s.x), .S = H * s.P * H.transpose() + R};
}

// how many standard deviations the cluster is from the prediction, squared: y^T S^-1 y
double gate_distance(const Innovation& innov)
{
    return innov.y.dot(innov.S.ldlt().solve(innov.y));
}

// moves the track towards the cluster and shrinks its uncertainty, the time doesn't change
State update(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg)
{
    const Innovation innov{innovation(s, z, cfg)};
    const Eigen::Matrix<double, 2, 4> H{get_measurement_matrix()};

    // K: how much to trust the cluster over the prediction
    // equal to P H^T S^-1, but solves instead of inverting S
    const Eigen::Matrix<double, 4, 2> K{innov.S.ldlt().solve(H * s.P).transpose()};

    const Eigen::Matrix4d A{Eigen::Matrix4d::Identity() - (K * H)};

    const Eigen::Matrix2d R{get_measurement_noise(cfg.sigma_pos)};

    // P uses the Joseph form, A P A^T + K R K^T
    return State{
        .t_s = s.t_s,
        .x = s.x + (K * innov.y),
        .P = (A * s.P * A.transpose()) + (K * R * K.transpose()),
    };
}

} // namespace rt::kf
