// Tests for the constant-velocity Kalman filter (docs/conventions.md, "Tracking").
//
// API under test, in rt::kf (include/rt/track/kalman_filter.hpp):
//   struct State      { double t_s; Eigen::Vector4d x; Eigen::Matrix4d P; }   x = [px, py, vx, vy]
//   struct Innovation { Eigen::Vector2d y; Eigen::Matrix2d S; }
//   State      init(const Eigen::Vector2d& z, double t_s, const TrackerConfig& cfg)
//   State      predict(const State& s, double t_s, const TrackerConfig& cfg)   throws if t_s <
//   s.t_s Innovation innovation(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg)
//   double     gate_distance(const Innovation& innov)                          squared, d^2
//   State      update(const State& s, const Eigen::Vector2d& z, const TrackerConfig& cfg)

#include "rt/configs.hpp"
#include "rt/track/kalman_filter.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace
{

// the starting values in docs/conventions.md, "Tracking"
constexpr rt::TrackerConfig kDefaultCfg{
    .sigma_accel = 2.5,
    .sigma_pos = 0.3,
    .sigma_vel_init = 10.0,
};

// one frame, 75 ms
constexpr double kDt = 0.075;

// a state built directly, so a test doesn't depend on init()
rt::kf::State make_state(double t_s, const Eigen::Vector4d& x, const Eigen::Matrix4d& P)
{
    return rt::kf::State{.t_s = t_s, .x = x, .P = P};
}

// diag(pos_var, pos_var, vel_var, vel_var): no correlation between any two state entries
Eigen::Matrix4d diag_cov(double pos_var, double vel_var)
{
    return Eigen::Vector4d(pos_var, pos_var, vel_var, vel_var).asDiagonal();
}

void expect_symmetric(const Eigen::Matrix4d& P, double tol = 1e-12)
{
    EXPECT_LE((P - P.transpose()).cwiseAbs().maxCoeff(), tol * P.cwiseAbs().maxCoeff())
        << "P is not symmetric:\n"
        << P;
}

// A target that moves exactly as the filter's model assumes: each axis gets a random
// acceleration, held constant over the step, with standard deviation sigma_accel. Its
// positions are measured with noise of standard deviation sigma_pos.
class ModelTarget
{
  public:
    ModelTarget(const Eigen::Vector4d& truth, const rt::TrackerConfig& cfg, unsigned seed)
        : truth_(truth), cfg_(cfg), rng_(seed)
    {
    }

    void step(double dt)
    {
        std::normal_distribution<double> accel(0.0, cfg_.sigma_accel);
        const double ax = accel(rng_);
        const double ay = accel(rng_);
        truth_(0) += truth_(2) * dt + 0.5 * ax * dt * dt;
        truth_(1) += truth_(3) * dt + 0.5 * ay * dt * dt;
        truth_(2) += ax * dt;
        truth_(3) += ay * dt;
    }

    [[nodiscard]]
    Eigen::Vector2d measure()
    {
        std::normal_distribution<double> noise(0.0, cfg_.sigma_pos);
        return {truth_(0) + noise(rng_), truth_(1) + noise(rng_)};
    }

    [[nodiscard]]
    const Eigen::Vector4d& truth() const
    {
        return truth_;
    }

  private:
    Eigen::Vector4d truth_;
    rt::TrackerConfig cfg_;
    std::mt19937 rng_;
};

} // namespace

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------

TEST(KalmanFilter, InitTakesPositionFromMeasurementWithZeroVelocity)
{
    const auto s = rt::kf::init({12.5, -3.0}, 4.2, kDefaultCfg);

    EXPECT_DOUBLE_EQ(s.t_s, 4.2);
    EXPECT_DOUBLE_EQ(s.x(0), 12.5);
    EXPECT_DOUBLE_EQ(s.x(1), -3.0);
    EXPECT_DOUBLE_EQ(s.x(2), 0.0);
    EXPECT_DOUBLE_EQ(s.x(3), 0.0);
}

TEST(KalmanFilter, InitCovarianceIsDiagonalWithConfiguredSigmas)
{
    // position and velocity sigmas differ, so swapping them is caught
    const auto s = rt::kf::init({0.0, 0.0}, 0.0, kDefaultCfg);

    const Eigen::Matrix4d expected = diag_cov(0.3 * 0.3, 10.0 * 10.0);
    EXPECT_TRUE(s.P.isApprox(expected)) << "P was:\n" << s.P;
}

// ---------------------------------------------------------------------------
// predict
// ---------------------------------------------------------------------------

TEST(KalmanFilter, PredictToSameTimeChangesNothing)
{
    // with dt = 0 the motion does nothing and the process noise is zero
    const auto s = make_state(1.0, {1.0, 2.0, 3.0, 4.0}, diag_cov(0.5, 2.0));
    const auto p = rt::kf::predict(s, 1.0, kDefaultCfg);

    EXPECT_DOUBLE_EQ(p.t_s, 1.0);
    EXPECT_TRUE(p.x.isApprox(s.x));
    EXPECT_TRUE(p.P.isApprox(s.P));
}

TEST(KalmanFilter, PredictMovesAtConstantVelocity)
{
    const auto s = make_state(2.0, {0.0, 0.0, 1.0, 2.0}, diag_cov(0.1, 0.1));
    const auto p = rt::kf::predict(s, 2.5, kDefaultCfg);

    EXPECT_DOUBLE_EQ(p.t_s, 2.5);
    EXPECT_NEAR(p.x(0), 0.5, 1e-12);
    EXPECT_NEAR(p.x(1), 1.0, 1e-12);
    EXPECT_NEAR(p.x(2), 1.0, 1e-12);
    EXPECT_NEAR(p.x(3), 2.0, 1e-12);
}

TEST(KalmanFilter, PredictCovarianceMatchesHandComputed)
{
    // P0 = diag(a, a, b, b). Per axis, F P0 F^T + Q gives
    //   position variance          a + b dt^2 + sa^2 dt^4 / 4
    //   position-velocity cov.     b dt       + sa^2 dt^3 / 2
    //   velocity variance          b          + sa^2 dt^2
    // and zero between the x and y axes. The axis blocks sit at indices (0, 2) and (1, 3).
    const double a = 0.4;
    const double b = 3.0;
    const double dt = 0.5;
    const double sa2 = kDefaultCfg.sigma_accel * kDefaultCfg.sigma_accel;
    const double pos = a + b * dt * dt + sa2 * std::pow(dt, 4) / 4.0;
    const double cross = b * dt + sa2 * std::pow(dt, 3) / 2.0;
    const double vel = b + sa2 * dt * dt;

    Eigen::Matrix4d expected;
    expected << pos, 0.0, cross, 0.0, //
        0.0, pos, 0.0, cross,         //
        cross, 0.0, vel, 0.0,         //
        0.0, cross, 0.0, vel;

    const auto p =
        rt::kf::predict(make_state(0.0, Eigen::Vector4d::Zero(), diag_cov(a, b)), dt, kDefaultCfg);
    EXPECT_TRUE(p.P.isApprox(expected, 1e-12)) << "P was:\n" << p.P << "\nexpected:\n" << expected;
}

TEST(KalmanFilter, PredictGrowsUncertaintyAndKeepsSymmetry)
{
    const auto s = rt::kf::init({5.0, 5.0}, 0.0, kDefaultCfg);
    const auto p = rt::kf::predict(s, kDt, kDefaultCfg);

    for (int i = 0; i < 4; ++i)
    {
        EXPECT_GT(p.P(i, i), s.P(i, i)) << "variance " << i << " did not grow";
    }
    expect_symmetric(p.P);
}

TEST(KalmanFilter, PredictInStepsReachesSamePositionAsOneStep)
{
    // coasting through several empty frames: the estimate must not depend on how the time
    // was split up (the covariance may, slightly, so only the mean is compared)
    const auto s = make_state(0.0, {10.0, -4.0, 6.0, 1.5}, diag_cov(0.2, 1.0));

    auto stepped = s;
    for (int k = 1; k <= 4; ++k)
    {
        stepped = rt::kf::predict(stepped, k * kDt, kDefaultCfg);
    }
    const auto once = rt::kf::predict(s, 4 * kDt, kDefaultCfg);

    EXPECT_DOUBLE_EQ(stepped.t_s, once.t_s);
    EXPECT_TRUE(stepped.x.isApprox(once.x, 1e-12));
}

TEST(KalmanFilter, PredictBackwardsInTimeThrows)
{
    // causality: a state can't be moved to a time before its own
    const auto s = make_state(3.0, Eigen::Vector4d::Zero(), diag_cov(1.0, 1.0));
    EXPECT_THROW(static_cast<void>(rt::kf::predict(s, 2.999, kDefaultCfg)), std::runtime_error);
}

// ---------------------------------------------------------------------------
// innovation and gate distance
// ---------------------------------------------------------------------------

TEST(KalmanFilter, InnovationIsMeasurementMinusPrediction)
{
    const auto s = make_state(0.0, {1.0, 2.0, 50.0, -50.0}, diag_cov(0.5, 2.0));
    const auto innov = rt::kf::innovation(s, {4.0, 1.5}, kDefaultCfg);

    // velocity plays no part: only position is measured
    EXPECT_NEAR(innov.y(0), 3.0, 1e-12);
    EXPECT_NEAR(innov.y(1), -0.5, 1e-12);
}

TEST(KalmanFilter, InnovationCovarianceIsPositionBlockPlusMeasurementNoise)
{
    // S = H P H^T + R: the top-left 2x2 of P, plus sigma_pos^2 on the diagonal
    Eigen::Matrix4d P;
    P << 2.0, 0.3, 0.7, 0.1, //
        0.3, 1.5, 0.2, 0.6,  //
        0.7, 0.2, 9.0, 0.4,  //
        0.1, 0.6, 0.4, 8.0;
    const auto innov =
        rt::kf::innovation(make_state(0.0, Eigen::Vector4d::Zero(), P), {0.0, 0.0}, kDefaultCfg);

    const double r = 0.3 * 0.3;
    Eigen::Matrix2d expected;
    expected << 2.0 + r, 0.3, //
        0.3, 1.5 + r;
    EXPECT_TRUE(innov.S.isApprox(expected, 1e-12)) << "S was:\n" << innov.S;
}

TEST(KalmanFilter, GateDistanceIsZeroAtPrediction)
{
    const auto s = make_state(0.0, {7.0, 8.0, 1.0, 1.0}, diag_cov(0.5, 2.0));
    EXPECT_NEAR(rt::kf::gate_distance(rt::kf::innovation(s, {7.0, 8.0}, kDefaultCfg)), 0.0, 1e-12);
}

TEST(KalmanFilter, GateDistanceMatchesHandComputed)
{
    // diagonal S: each axis contributes (y_i / sigma_i)^2, here (2/2)^2 + (1/1)^2 = 2
    rt::kf::Innovation diag{.y = {2.0, 1.0}, .S = Eigen::Vector2d(4.0, 1.0).asDiagonal()};
    EXPECT_NEAR(rt::kf::gate_distance(diag), 2.0, 1e-12);

    // correlated S = [[2, 1], [1, 2]], S^-1 = [[2, -1], [-1, 2]] / 3, y = (1, 0): d^2 = 2/3
    Eigen::Matrix2d S;
    S << 2.0, 1.0, //
        1.0, 2.0;
    EXPECT_NEAR(rt::kf::gate_distance({.y = {1.0, 0.0}, .S = S}), 2.0 / 3.0, 1e-12);
}

TEST(KalmanFilter, GateDistanceShrinksAsUncertaintyGrows)
{
    // the same 1 m miss is less surprising for a more uncertain track
    const Eigen::Vector4d x(0.0, 0.0, 0.0, 0.0);
    const Eigen::Vector2d z(1.0, 0.0);
    const double sure = rt::kf::gate_distance(
        rt::kf::innovation(make_state(0.0, x, diag_cov(0.1, 1.0)), z, kDefaultCfg));
    const double unsure = rt::kf::gate_distance(
        rt::kf::innovation(make_state(0.0, x, diag_cov(5.0, 1.0)), z, kDefaultCfg));
    EXPECT_GT(sure, unsure);
}

// ---------------------------------------------------------------------------
// update
// ---------------------------------------------------------------------------

TEST(KalmanFilter, UpdateAtPredictionKeepsEstimateAndShrinksUncertainty)
{
    const auto s = rt::kf::predict(rt::kf::init({3.0, 4.0}, 0.0, kDefaultCfg), kDt, kDefaultCfg);
    const Eigen::Vector2d at_prediction = s.x.head<2>();
    const auto u = rt::kf::update(s, at_prediction, kDefaultCfg);

    EXPECT_TRUE(u.x.isApprox(s.x, 1e-12));
    for (int i = 0; i < 4; ++i)
    {
        EXPECT_LT(u.P(i, i), s.P(i, i)) << "variance " << i << " did not shrink";
    }
}

TEST(KalmanFilter, UpdateMatchesHandComputedForUncorrelatedState)
{
    // With no position-velocity correlation, each position axis is a 1D blend:
    //   gain k = p / (p + r), new position = old + k * miss, new variance = p r / (p + r)
    // and the velocity is left alone, since nothing links it to position yet.
    const double p = 0.5;
    const double v = 4.0;
    const double r = 0.3 * 0.3;
    const auto s = make_state(1.0, {0.0, 0.0, 2.0, -1.0}, diag_cov(p, v));
    const auto u = rt::kf::update(s, {1.0, -2.0}, kDefaultCfg);

    const double k = p / (p + r);
    EXPECT_NEAR(u.x(0), k * 1.0, 1e-12);
    EXPECT_NEAR(u.x(1), k * -2.0, 1e-12);
    EXPECT_NEAR(u.x(2), 2.0, 1e-12);
    EXPECT_NEAR(u.x(3), -1.0, 1e-12);
    EXPECT_NEAR(u.P(0, 0), p * r / (p + r), 1e-12);
    EXPECT_NEAR(u.P(1, 1), p * r / (p + r), 1e-12);
    EXPECT_NEAR(u.P(2, 2), v, 1e-12);
    EXPECT_NEAR(u.P(3, 3), v, 1e-12);
}

TEST(KalmanFilter, UpdateTrustsMeasurementMoreWhenTrackIsUncertain)
{
    const Eigen::Vector4d x(0.0, 0.0, 0.0, 0.0);
    const Eigen::Vector2d z(1.0, 0.0);
    const auto unsure = rt::kf::update(make_state(0.0, x, diag_cov(100.0, 1.0)), z, kDefaultCfg);
    const auto sure = rt::kf::update(make_state(0.0, x, diag_cov(1e-4, 1.0)), z, kDefaultCfg);

    // the result always lands between prediction (0) and measurement (1)
    EXPECT_GT(unsure.x(0), 0.99);
    EXPECT_LT(unsure.x(0), 1.0);
    EXPECT_GT(sure.x(0), 0.0);
    EXPECT_LT(sure.x(0), 0.01);
}

TEST(KalmanFilter, UpdateInOneAxisLeavesTheOtherAlone)
{
    // a miss purely in x must not move y or vy: catches mixed-up indices
    const auto s = rt::kf::predict(rt::kf::init({0.0, 0.0}, 0.0, kDefaultCfg), kDt, kDefaultCfg);
    const auto u = rt::kf::update(s, {0.5, 0.0}, kDefaultCfg);

    EXPECT_GT(u.x(0), 0.0);
    EXPECT_GT(u.x(2), 0.0);
    EXPECT_NEAR(u.x(1), 0.0, 1e-12);
    EXPECT_NEAR(u.x(3), 0.0, 1e-12);
}

TEST(KalmanFilter, UpdateCorrectsVelocityThroughCorrelation)
{
    // after a predict, position and velocity are correlated: a measurement ahead of the
    // prediction means the object is faster than thought
    const auto s = make_state(0.0, {0.0, 0.0, 5.0, 0.0}, diag_cov(0.1, 4.0));
    const auto p = rt::kf::predict(s, kDt, kDefaultCfg);
    const Eigen::Vector2d ahead(p.x(0) + 0.3, p.x(1));
    const Eigen::Vector2d behind(p.x(0) - 0.3, p.x(1));

    EXPECT_GT(rt::kf::update(p, ahead, kDefaultCfg).x(2), 5.0);
    EXPECT_LT(rt::kf::update(p, behind, kDefaultCfg).x(2), 5.0);
}

TEST(KalmanFilter, UpdateKeepsTime)
{
    // the measurement is taken to be at the state's time; only predict moves time
    const auto s = make_state(6.3, Eigen::Vector4d::Zero(), diag_cov(1.0, 1.0));
    EXPECT_DOUBLE_EQ(rt::kf::update(s, {1.0, 1.0}, kDefaultCfg).t_s, 6.3);
}

// ---------------------------------------------------------------------------
// the whole loop
// ---------------------------------------------------------------------------

TEST(KalmanFilter, FollowsNoisyConstantVelocityTarget)
{
    // a target at (8, -3) m/s, no acceleration, measured with the configured noise
    constexpr rt::TrackerConfig kCalm{.sigma_accel = 0.5, .sigma_pos = 0.3, .sigma_vel_init = 10.0};
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, kCalm.sigma_pos);
    const Eigen::Vector2d start(20.0, 40.0);
    const Eigen::Vector2d vel(8.0, -3.0);

    auto s = rt::kf::init(start + Eigen::Vector2d(noise(rng), noise(rng)), 0.0, kCalm);
    for (int k = 1; k <= 40; ++k)
    {
        const double t = k * kDt;
        const Eigen::Vector2d truth = start + vel * t;
        s = rt::kf::update(rt::kf::predict(s, t, kCalm),
                           truth + Eigen::Vector2d(noise(rng), noise(rng)), kCalm);
    }

    const Eigen::Vector2d truth_end = start + vel * (40 * kDt);
    EXPECT_LT((s.x.head<2>() - truth_end).norm(), 0.3) << "position: " << s.x.head<2>().transpose();
    EXPECT_LT((s.x.tail<2>() - vel).norm(), 0.5) << "velocity: " << s.x.tail<2>().transpose();
}

TEST(KalmanFilter, IsConsistentOnItsOwnModel)
{
    // The standard filter check. On targets that move exactly as the model assumes (and start
    // with a velocity drawn from the init uncertainty), the filter's claimed uncertainty must
    // match its real errors:
    //   - the gate distance d^2 of each true measurement averages 2 (the measurement's
    //     dimension), since it follows a chi-square distribution with 2 degrees of freedom
    //   - the state error e^T P^-1 e averages 4 (the state's dimension)
    // Too small means the filter thinks it's worse than it is; too large, better.
    constexpr int kRuns = 200;
    constexpr int kSteps = 50;
    std::mt19937 seeds(2024);
    std::normal_distribution<double> init_vel(0.0, kDefaultCfg.sigma_vel_init);

    double nis_sum = 0.0;
    double nees_sum = 0.0;
    std::size_t n = 0;
    for (int run = 0; run < kRuns; ++run)
    {
        const Eigen::Vector4d start(0.0, 0.0, init_vel(seeds), init_vel(seeds));
        ModelTarget target(start, kDefaultCfg, seeds());

        auto s = rt::kf::init(target.measure(), 0.0, kDefaultCfg);
        for (int k = 1; k <= kSteps; ++k)
        {
            target.step(kDt);
            const Eigen::Vector2d z = target.measure();
            s = rt::kf::predict(s, k * kDt, kDefaultCfg);
            nis_sum += rt::kf::gate_distance(rt::kf::innovation(s, z, kDefaultCfg));
            s = rt::kf::update(s, z, kDefaultCfg);

            const Eigen::Vector4d e = target.truth() - s.x;
            nees_sum += e.dot(s.P.ldlt().solve(e));
            ++n;
        }
    }

    // 10,000 samples: the averages' standard errors are about 0.02 and 0.03
    EXPECT_NEAR(nis_sum / static_cast<double>(n), 2.0, 0.1);
    EXPECT_NEAR(nees_sum / static_cast<double>(n), 4.0, 0.2);
}

TEST(KalmanFilter, CovarianceStaysSymmetricAndPositiveOverLongRun)
{
    // 10,000 frames is about 12.5 minutes: longer than any sequence
    ModelTarget target({0.0, 0.0, 10.0, 0.0}, kDefaultCfg, 99);
    auto s = rt::kf::init(target.measure(), 0.0, kDefaultCfg);
    for (int k = 1; k <= 10'000; ++k)
    {
        target.step(kDt);
        s = rt::kf::update(rt::kf::predict(s, k * kDt, kDefaultCfg), target.measure(), kDefaultCfg);
    }

    expect_symmetric(s.P, 1e-9);
    EXPECT_EQ(Eigen::LLT<Eigen::Matrix4d>(s.P).info(), Eigen::Success) << "P is not positive:\n"
                                                                       << s.P;
}
