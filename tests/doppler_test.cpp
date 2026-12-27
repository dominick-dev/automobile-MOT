// Tests for using radar speed in the tracker (docs/conventions.md, "Tracking").
//
// API under test, in rt::kf (include/rt/track/kalman_filter.hpp):
//   State update_doppler(const State& s, double vr, const Eigen::Vector2d& line_of_sight,
//                        const TrackerConfig& cfg)
//       vr is a cluster's vr_comp: speed along line_of_sight in m/s, (-) means approaching
//       line_of_sight is a unit vector from the car to the cluster, in the sequence frame
//
// The rules:
//   - predicted speed is the track's velocity along line_of_sight
//   - a reading is ignored if its squared distance in standard deviations is over cfg.doppler_gate
//   - the tracker does this after every position update, and once when it starts a new track

#include "rt/configs.hpp"
#include "rt/track/kalman_filter.hpp"
#include "rt/track/tracker.hpp"
#include "rt/types.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace
{

using rt::kf::update_doppler;

// one frame, 75 ms
constexpr double kDt = 0.075;

constexpr rt::TrackerConfig kCfg{
    .sigma_accel = 2.5,
    .sigma_pos = 0.3,
    .sigma_vel_init = 10.0,
    .gate_threshold = 9.21,
    .sigma_doppler = 1.0,
    .doppler_gate = 9.0,
    .confirm_hits = 1,
    .confirm_window = 1,
    .misses_before_delete = 5,
};

// moving at (8, 6) m/s, with a standard deviation of 2 m/s on each axis
rt::kf::State moving_state()
{
    return rt::kf::State{
        .t_s = 3.0,
        .x = Eigen::Vector4d(20.0, 5.0, 8.0, 6.0),
        .P = Eigen::Matrix4d(Eigen::Vector4d(0.1, 0.1, 4.0, 4.0).asDiagonal()),
    };
}

struct Reading
{
    double x{};
    double y{};
    double vr{};
};

// Feeds a tracker one frame at a time, with the car at a chosen position.
class Scene
{
  public:
    rt::TrackFrame step(const std::vector<Reading>& clusters, const Eigen::Vector2d& car = {0, 0})
    {
        t_ += kDt;
        rt::ClusterFrame frame{};
        frame.frame_idx = idx_++;
        frame.frame_time = t_;
        frame.ego_state.x_seq = car.x();
        frame.ego_state.y_seq = car.y();
        for (const Reading& r : clusters)
        {
            rt::Cluster c{};
            c.t_s = t_;
            c.seq_x = r.x;
            c.seq_y = r.y;
            c.vr_comp = r.vr;
            frame.clusters.push_back(c);
        }
        return tracker_.process(frame);
    }

  private:
    rt::Tracker tracker_{kCfg};
    std::int64_t idx_{};
    double t_{};
};

// the only reported object. Fails the test if there isn't exactly one
rt::TrackedObject only_object(const rt::TrackFrame& frame)
{
    if (frame.tracked_objs.size() != 1)
    {
        ADD_FAILURE() << "expected 1 tracked object, got " << frame.tracked_objs.size();
        return {.obj_id = -1};
    }
    return frame.tracked_objs[0];
}

} // namespace

// ---- update_doppler ----

TEST(Doppler, CorrectsTheSpeedStraightAhead)
{
    // predicted 8, measured 10. S = 4 + 1 = 5, so it moves 4/5 of the way
    const auto s = update_doppler(moving_state(), 10.0, {1.0, 0.0}, kCfg);

    EXPECT_NEAR(s.x(2), 9.6, 1e-9);
    EXPECT_NEAR(s.P(2, 2), 0.8, 1e-9);

    // nothing is learned about sideways speed or position
    EXPECT_NEAR(s.x(3), 6.0, 1e-9);
    EXPECT_NEAR(s.P(3, 3), 4.0, 1e-9);
    EXPECT_NEAR(s.x(0), 20.0, 1e-9);
    EXPECT_NEAR(s.x(1), 5.0, 1e-9);
}

TEST(Doppler, CorrectsAlongADiagonalLineOfSight)
{
    // predicted 8 * 0.6 + 6 * 0.8 = 9.6, measured 10.6. S = 5, K = (0.48, 0.64)
    const auto s = update_doppler(moving_state(), 10.6, {0.6, 0.8}, kCfg);

    EXPECT_NEAR(s.x(2), 8.48, 1e-9);
    EXPECT_NEAR(s.x(3), 6.64, 1e-9);
    EXPECT_NEAR(s.P(2, 2), 2.848, 1e-9);
    EXPECT_NEAR(s.P(3, 3), 1.952, 1e-9);
    EXPECT_NEAR(s.P(2, 3), -1.536, 1e-9);
    EXPECT_NEAR(s.P(3, 2), -1.536, 1e-9);
}

TEST(Doppler, AMatchingSpeedOnlyShrinksTheUncertainty)
{
    const auto s = update_doppler(moving_state(), 9.6, {0.6, 0.8}, kCfg);

    EXPECT_TRUE(s.x.isApprox(moving_state().x, 1e-12));
    EXPECT_LT(s.P(2, 2), 4.0);
    EXPECT_LT(s.P(3, 3), 4.0);
}

TEST(Doppler, NegativeMeansApproaching)
{
    // unknown velocity, object ahead and coming closer, so it moves in -x
    const auto start = rt::kf::init({20.0, 0.0}, 0.0, kCfg);
    const auto s = update_doppler(start, -5.0, {1.0, 0.0}, kCfg);
    EXPECT_NEAR(s.x(2), -5.0 * 100.0 / 101.0, 1e-9);
    EXPECT_NEAR(s.x(3), 0.0, 1e-9);
}

TEST(Doppler, CorrectsPositionThroughCorrelation)
{
    // if the track is faster than thought, it's also further along
    auto start = moving_state();
    start.P(0, 2) = start.P(2, 0) = 0.5;
    const auto s = update_doppler(start, 10.0, {1.0, 0.0}, kCfg);
    EXPECT_NEAR(s.x(0), 20.0 + 2.0 * 0.5 / 5.0, 1e-9);
    EXPECT_NEAR(s.P(0, 0), 0.1 - 0.5 * 0.5 / 5.0, 1e-9);
}

TEST(Doppler, IgnoresAReadingOutsideTheGate)
{
    // S = 5 and the gate is 9, so the limit is sqrt(45) = 6.71 m/s off
    const auto start = moving_state();
    for (const double off : {6.8, -6.8, 60.0})
    {
        const auto s = update_doppler(start, 8.0 + off, {1.0, 0.0}, kCfg);
        EXPECT_EQ(s.x, start.x) << off;
        EXPECT_EQ(s.P, start.P) << off;
        EXPECT_DOUBLE_EQ(s.t_s, start.t_s) << off;
    }
    EXPECT_GT(update_doppler(start, 8.0 + 6.6, {1.0, 0.0}, kCfg).x(2), 13.0);
    EXPECT_LT(update_doppler(start, 8.0 - 6.6, {1.0, 0.0}, kCfg).x(2), 3.0);
}

TEST(Doppler, UsesTheConfiguredGate)
{
    auto cfg = kCfg;
    cfg.doppler_gate = 1.0; // limit sqrt(5) = 2.24 m/s
    EXPECT_NEAR(update_doppler(moving_state(), 10.3, {1.0, 0.0}, cfg).x(2), 8.0, 1e-12);
    EXPECT_GT(update_doppler(moving_state(), 10.2, {1.0, 0.0}, cfg).x(2), 9.0);
}

TEST(Doppler, UsesTheConfiguredNoise)
{
    auto cfg = kCfg;
    cfg.sigma_doppler = 2.0; // S = 4 + 4 = 8, so it only moves halfway
    const auto s = update_doppler(moving_state(), 10.0, {1.0, 0.0}, cfg);
    EXPECT_NEAR(s.x(2), 9.0, 1e-9);
    EXPECT_NEAR(s.P(2, 2), 2.0, 1e-9);
}

TEST(Doppler, KeepsTime)
{
    EXPECT_DOUBLE_EQ(update_doppler(moving_state(), 9.0, {1.0, 0.0}, kCfg).t_s, 3.0);
}

TEST(Doppler, CovarianceStaysValidOverALongRun)
{
    // P must stay symmetric with no negative variances, however many updates it goes through
    std::mt19937 rng(5);
    std::normal_distribution<double> noise(0.0, 1.0);
    auto s = rt::kf::init({30.0, 0.0}, 0.0, kCfg);
    for (int k = 1; k <= 5000; ++k)
    {
        s = rt::kf::predict(s, k * kDt, kCfg);
        s = rt::kf::update(s, {30.0 + 0.3 * noise(rng), 0.3 * noise(rng)}, kCfg);
        const double angle = 0.01 * k;
        s = update_doppler(s, noise(rng), {std::cos(angle), std::sin(angle)}, kCfg);
    }
    EXPECT_LT((s.P - s.P.transpose()).cwiseAbs().maxCoeff(), 1e-12);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> eigen(s.P);
    EXPECT_GT(eigen.eigenvalues().minCoeff(), 0.0);
}

// ---- in the tracker ----

TEST(TrackerDoppler, ANewTrackStartsWithTheRadarSpeed)
{
    Scene scene;
    const auto obj = only_object(scene.step({{20.0, 0.0, 10.0}}));
    EXPECT_NEAR(obj.vx, 10.0 * 100.0 / 101.0, 1e-9);
    EXPECT_NEAR(obj.vy, 0.0, 1e-9);
}

TEST(TrackerDoppler, LineOfSightStartsAtTheCar)
{
    // the object is straight "up" from the car, but not from the sequence origin
    Scene scene;
    const auto obj = only_object(scene.step({{100.0, 70.0, 10.0}}, {100.0, 50.0}));
    EXPECT_NEAR(obj.vx, 0.0, 1e-9);
    EXPECT_NEAR(obj.vy, 10.0 * 100.0 / 101.0, 1e-9);
}

TEST(TrackerDoppler, UsesTheSpeedOnEveryHit)
{
    // the position never changes, so only the radar speed can raise the velocity
    Scene scene;
    scene.step({{20.0, 0.0, 0.0}});
    const auto obj = only_object(scene.step({{20.0, 0.0, 2.0}}));
    EXPECT_GT(obj.vx, 0.5);
}

TEST(TrackerDoppler, UsesTheCarsPositionInEachFrame)
{
    // the car drives from below the object to its left, so the second reading is along x
    Scene scene;
    scene.step({{20.0, 20.0, 0.0}}, {20.0, 0.0});
    const auto obj = only_object(scene.step({{20.0, 20.0, 5.0}}, {0.0, 20.0}));
    EXPECT_GT(obj.vx, 2.0);
    EXPECT_LT(std::abs(obj.vy), 0.1);
}

TEST(TrackerDoppler, ABadSpeedDoesntLoseTheTrack)
{
    // one wild reading in the right place: the position still counts as a hit
    Scene scene;
    double x = 20.0;
    std::int64_t id = -1;
    for (int k = 0; k < 20; ++k)
    {
        id = only_object(scene.step({{x, 0.0, 10.0}})).obj_id;
        x += 10.0 * kDt;
    }
    const auto obj = only_object(scene.step({{x, 0.0, -60.0}}));
    EXPECT_EQ(obj.obj_id, id);
    EXPECT_EQ(obj.misses_in_a_row, 0U);
    EXPECT_NEAR(obj.vx, 10.0, 0.2);
}

TEST(TrackerDoppler, EachTrackGetsItsOwnClustersSpeed)
{
    // the clusters swap places in the list, and a false one is added at the front
    Scene scene;
    scene.step({{20.0, 0.0, 0.0}, {60.0, 0.0, 0.0}});
    const auto frame = scene.step({{0.0, 90.0, 0.0}, {60.0, 0.0, -3.0}, {20.0, 0.0, 3.0}});

    ASSERT_EQ(frame.tracked_objs.size(), 3U);
    for (const auto& obj : frame.tracked_objs)
    {
        const double want = obj.y_seq > 45.0 ? 0.0 : (obj.x_seq < 40.0 ? 1.0 : -1.0);
        EXPECT_GT(obj.vx * want, want == 0.0 ? -1.0 : 1.0) << "object at x " << obj.x_seq;
    }
}

TEST(TrackerDoppler, FollowsNoisyObjectsFromAMovingCar)
{
    // four objects going different ways, seen from a car driving at 10 m/s, with some bad speeds
    struct Truth
    {
        double x{};
        double y{};
        double vx{};
        double vy{};
    };
    std::vector<Truth> objects{{40.0, 0.0, 12.0, 0.0},
                               {60.0, 30.0, -8.0, 0.0},
                               {20.0, -30.0, 0.0, 5.0},
                               {0.0, 60.0, 6, -6}};
    std::mt19937 rng(3);
    std::normal_distribution<double> noise(0.0, 1.0);
    std::bernoulli_distribution bad(0.05);

    Scene scene;
    Eigen::Vector2d car(0.0, 0.0);
    rt::TrackFrame frame{};
    for (int k = 0; k < 60; ++k)
    {
        std::vector<Reading> clusters;
        car.x() += 10.0 * kDt;
        for (Truth& o : objects)
        {
            o.x += o.vx * kDt;
            o.y += o.vy * kDt;
            const Eigen::Vector2d sight = (Eigen::Vector2d(o.x, o.y) - car).normalized();
            const double vr = o.vx * sight.x() + o.vy * sight.y();
            clusters.push_back({o.x + 0.2 * noise(rng), o.y + 0.2 * noise(rng),
                                bad(rng) ? 40.0 : vr + 0.5 * noise(rng)});
        }
        std::ranges::shuffle(clusters, rng);
        frame = scene.step(clusters, car);
    }

    ASSERT_EQ(frame.tracked_objs.size(), objects.size());
    for (const Truth& o : objects)
    {
        const auto near =
            std::ranges::min_element(frame.tracked_objs, {}, [&o](const auto& t)
                                     { return std::hypot(t.x_seq - o.x, t.y_seq - o.y); });
        EXPECT_LT(near->obj_id, 4); // never lost and restarted
        EXPECT_NEAR(near->vx, o.vx, 1.5);
        EXPECT_NEAR(near->vy, o.vy, 1.5);
    }
}
