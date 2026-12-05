#include "rt/geometry/geometry.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

// Hand-worked cases for process_geometry. Each test isolates one step (sensor -> car,
// car -> sequence, pose interpolation, vr compensation, bearing) by keeping the others
// trivial: sensors at the car origin facing forward, and a still ego at the sequence origin.

namespace
{

constexpr double kTol = 1e-9;
constexpr double kPi = std::numbers::pi;

// Odometry covering [0, 10 ms] with the same pose at both ends.
std::vector<rt::EgoState> still_ego(double x, double y, double yaw, double vx = 0.0,
                                    double yaw_rate = 0.0)
{
    const rt::EgoState s{.x_seq = x, .y_seq = y, .yaw_seq = yaw, .vx = vx, .yaw_rate = yaw_rate};
    rt::EgoState a = s;
    rt::EgoState b = s;
    a.t_s = 0.0;
    b.t_s = 0.010;
    return {a, b};
}

rt::RawDetection det(double t_s, std::uint8_t sensor_id, double range, double azimuth,
                     double vr = 0.0)
{
    return rt::RawDetection{
        .t_s = t_s,
        .sensor_id = sensor_id,
        .range_sc = range,
        .azimuth_sc = azimuth,
        .rcs = 0.0,
        .vr = vr,
    };
}

rt::RawFrame frame(std::vector<rt::RawDetection> dets, std::vector<rt::EgoState> egos,
                   double frame_time = 0.005)
{
    return rt::RawFrame{
        .frame_idx = 7,
        .frame_time = frame_time,
        .detections = std::move(dets),
        .ego_states = std::move(egos),
    };
}

// All four sensors at the car origin, facing forward; tests override the ones they use.
rt::SensorArray origin_sensors()
{
    return rt::SensorArray{};
}

} // namespace

TEST(GeometryTest, PassesThroughFrameFieldsAndKeepsDetectionOrder)
{
    auto d0 = det(0.002, 3, 5.0, 0.0);
    d0.rcs = -4.5;
    const auto d1 = det(0.004, 1, 2.0, 0.0);

    const auto out = rt::process_geometry(frame({d0, d1}, still_ego(0, 0, 0)), origin_sensors());

    EXPECT_EQ(out.frame_idx, 7);
    EXPECT_DOUBLE_EQ(out.frame_time, 0.005);
    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_DOUBLE_EQ(out.detections[0].t_s, 0.002);
    EXPECT_EQ(out.detections[0].sensor_id, 3);
    EXPECT_DOUBLE_EQ(out.detections[0].rcs, -4.5);
    EXPECT_DOUBLE_EQ(out.detections[0].range, 5.0);
    EXPECT_EQ(out.detections[1].sensor_id, 1);
    EXPECT_DOUBLE_EQ(out.detections[1].range, 2.0);
}

TEST(GeometryTest, SensorToCarUsesMountingPositionAndYaw)
{
    // sensor 2 mounted at (1, 2) facing left; a target 3 m straight ahead of it is at car (1, 5)
    auto sensors = origin_sensors();
    sensors[1] = rt::SensorMount{.x = 1.0, .y = 2.0, .yaw = kPi / 2};

    const auto out =
        rt::process_geometry(frame({det(0.005, 2, 3.0, 0.0)}, still_ego(0, 0, 0)), sensors);

    ASSERT_EQ(out.detections.size(), 1U);
    EXPECT_NEAR(out.detections[0].x_seq, 1.0, kTol);
    EXPECT_NEAR(out.detections[0].y_seq, 5.0, kTol);
}

TEST(GeometryTest, CarToSeqRotatesByEgoYawThenTranslates)
{
    // ego at (100, 50) facing -x: car forward is seq -x, car left is seq -y
    const auto ahead = det(0.005, 1, 4.0, 0.0);      // car (4, 0)
    const auto left = det(0.005, 1, 2.0, kPi / 2.0); // car (0, 2)

    const auto out =
        rt::process_geometry(frame({ahead, left}, still_ego(100, 50, kPi)), origin_sensors());

    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_NEAR(out.detections[0].x_seq, 96.0, kTol);
    EXPECT_NEAR(out.detections[0].y_seq, 50.0, kTol);
    EXPECT_NEAR(out.detections[1].x_seq, 100.0, kTol);
    EXPECT_NEAR(out.detections[1].y_seq, 48.0, kTol);
}

TEST(GeometryTest, PlacesEachDetectionWithThePoseAtItsOwnTime)
{
    // ego drives +x from 0 to 10 m over 10 ms; targets 1 m ahead at 2.5 ms and 7.5 ms
    const std::vector<rt::EgoState> egos{
        {.t_s = 0.0, .x_seq = 0.0},
        {.t_s = 0.010, .x_seq = 10.0},
    };

    const auto out = rt::process_geometry(
        frame({det(0.0025, 1, 1.0, 0.0), det(0.0075, 1, 1.0, 0.0)}, egos), origin_sensors());

    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_NEAR(out.detections[0].x_seq, 3.5, kTol);
    EXPECT_NEAR(out.detections[1].x_seq, 8.5, kTol);
}

TEST(GeometryTest, FramePoseIsInterpolatedAtFrameTimeEvenWithNoDetections)
{
    const std::vector<rt::EgoState> egos{
        {.t_s = 0.0, .x_seq = 0.0, .y_seq = 0.0, .yaw_seq = 0.2, .vx = 10.0, .yaw_rate = 0.0},
        {.t_s = 0.100, .x_seq = 10.0, .y_seq = 20.0, .yaw_seq = 0.6, .vx = 20.0, .yaw_rate = 0.2},
    };

    const auto out = rt::process_geometry(frame({}, egos, 0.025), origin_sensors()); // f = 0.25

    EXPECT_TRUE(out.detections.empty());
    const auto& e = out.ego_state;
    EXPECT_NEAR(e.t_s, 0.025, kTol);
    EXPECT_NEAR(e.x_seq, 2.5, kTol);
    EXPECT_NEAR(e.y_seq, 5.0, kTol);
    EXPECT_NEAR(e.yaw_seq, 0.3, kTol);
    EXPECT_NEAR(e.vx, 12.5, kTol);
    EXPECT_NEAR(e.yaw_rate, 0.05, kTol);
}

TEST(GeometryTest, InterpolatesYawTheShortWayAcrossPi)
{
    // 3.1 -> -3.1 is a 0.083 rad left turn through pi, not a 6.2 rad right turn through 0
    const std::vector<rt::EgoState> egos{
        {.t_s = 0.0, .yaw_seq = 3.1},
        {.t_s = 0.010, .yaw_seq = -3.1},
    };

    const auto out = rt::process_geometry(frame({}, egos, 0.005), origin_sensors());

    EXPECT_NEAR(std::abs(out.ego_state.yaw_seq), kPi, kTol);
}

TEST(GeometryTest, DetectionAtTheLastOdometryTimeUsesThatSample)
{
    const std::vector<rt::EgoState> egos{
        {.t_s = 0.0, .x_seq = 0.0},
        {.t_s = 0.010, .x_seq = 10.0},
    };

    const auto out = rt::process_geometry(frame({det(0.010, 1, 1.0, 0.0)}, egos), origin_sensors());

    ASSERT_EQ(out.detections.size(), 1U);
    EXPECT_NEAR(out.detections[0].x_seq, 11.0, kTol);
}

TEST(GeometryTest, CompensatesVrForEgoTranslation)
{
    // ego at 10 m/s: a static target ahead reads -10, one moving away at 5 m/s reads -5
    const auto still = det(0.005, 1, 20.0, 0.0, -10.0);
    const auto moving = det(0.005, 1, 30.0, 0.0, -5.0);

    const auto out =
        rt::process_geometry(frame({still, moving}, still_ego(0, 0, 0, 10.0)), origin_sensors());

    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_NEAR(out.detections[0].vr_comp, 0.0, kTol);
    EXPECT_NEAR(out.detections[1].vr_comp, 5.0, kTol);
}

TEST(GeometryTest, CompensatesVrForEgoRotationAtAnOffsetSensor)
{
    // ego spinning at 1 rad/s in place; sensor at (2, 1) moves at (-1, 2) m/s.
    // static targets: ahead reads +1 (sensor backing away), left reads -2 (sensor closing in)
    auto sensors = origin_sensors();
    sensors[0] = rt::SensorMount{.x = 2.0, .y = 1.0, .yaw = 0.0};
    const auto ahead = det(0.005, 1, 10.0, 0.0, 1.0);
    const auto left = det(0.005, 1, 10.0, kPi / 2.0, -2.0);

    const auto out =
        rt::process_geometry(frame({ahead, left}, still_ego(0, 0, 0, 0.0, 1.0)), sensors);

    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_NEAR(out.detections[0].vr_comp, 0.0, kTol);
    EXPECT_NEAR(out.detections[1].vr_comp, 0.0, kTol);
}

TEST(GeometryTest, BearingIsTheLineOfSightInTheSequenceFrameWrapped)
{
    // sensor faces left (pi/2), target behind it (pi/2 more), ego faces +y (pi/2 more):
    // 3pi/2 total, which wraps to -pi/2
    auto sensors = origin_sensors();
    sensors[0].yaw = kPi / 2.0;

    const auto out = rt::process_geometry(
        frame({det(0.005, 1, 1.0, kPi / 2.0)}, still_ego(0, 0, kPi / 2.0)), sensors);

    ASSERT_EQ(out.detections.size(), 1U);
    EXPECT_NEAR(out.detections[0].bearing_seq, -kPi / 2.0, kTol);
}

TEST(GeometryTest, ThrowsOnSensorIdOutsideOneToFour)
{
    const auto egos = still_ego(0, 0, 0);
    EXPECT_THROW(
        (void)rt::process_geometry(frame({det(0.005, 0, 1.0, 0.0)}, egos), origin_sensors()),
        std::runtime_error);
    EXPECT_THROW(
        (void)rt::process_geometry(frame({det(0.005, 5, 1.0, 0.0)}, egos), origin_sensors()),
        std::runtime_error);
    EXPECT_NO_THROW(
        (void)rt::process_geometry(frame({det(0.005, 4, 1.0, 0.0)}, egos), origin_sensors()));
}

TEST(GeometryTest, ThrowsWhenADetectionIsOutsideOdometryCoverage)
{
    const auto egos = still_ego(0, 0, 0); // covers [0, 10 ms]
    EXPECT_THROW(
        (void)rt::process_geometry(frame({det(-0.001, 1, 1.0, 0.0)}, egos), origin_sensors()),
        std::runtime_error);
    EXPECT_THROW(
        (void)rt::process_geometry(frame({det(0.011, 1, 1.0, 0.0)}, egos), origin_sensors()),
        std::runtime_error);
}
