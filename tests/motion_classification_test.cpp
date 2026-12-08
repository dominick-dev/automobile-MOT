#include "rt/configs.hpp"
#include "rt/motion/motion_classification.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace
{

// use default cfg for testing
const rt::PipelineConfig cfg{0.3};

constexpr double kInf = std::numeric_limits<double>::infinity();

// sensor_id doubles as a tag so tests can tell which detections survived
rt::SeqDetection det(double vr_comp, std::uint8_t tag)
{
    return rt::SeqDetection{
        .t_s = 0.01 * tag,
        .sensor_id = tag,
        .x_seq = 10.0 + tag,
        .y_seq = -5.0 - tag,
        .range = 20.0 + tag,
        .bearing_seq = 0.1 * tag,
        .rcs = -3.0 * tag,
        .vr_comp = vr_comp,
    };
}

rt::SeqFrame frame(std::vector<rt::SeqDetection> dets)
{
    return rt::SeqFrame{
        .frame_idx = 42,
        .frame_time = 3.15,
        .ego_state =
            {
                .t_s = 3.15,
                .x_seq = 100.0,
                .y_seq = 50.0,
                .yaw_seq = 1.0,
                .vx = 12.0,
                .yaw_rate = 0.1,
            },
        .detections = std::move(dets),
    };
}

// gtest's EXPECT macros each expand to a branch, which is all the complexity check counts here
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void expect_same_detection(const rt::SeqDetection& got, const rt::SeqDetection& want)
{
    EXPECT_DOUBLE_EQ(got.t_s, want.t_s);
    EXPECT_EQ(got.sensor_id, want.sensor_id);
    EXPECT_DOUBLE_EQ(got.x_seq, want.x_seq);
    EXPECT_DOUBLE_EQ(got.y_seq, want.y_seq);
    EXPECT_DOUBLE_EQ(got.range, want.range);
    EXPECT_DOUBLE_EQ(got.bearing_seq, want.bearing_seq);
    EXPECT_DOUBLE_EQ(got.rcs, want.rcs);
    EXPECT_DOUBLE_EQ(got.vr_comp, want.vr_comp);
}

} // namespace

TEST(MotionClassificationTest, KeepsMovingDetectionsInBothDirections)
{
    // receding (+) and approaching (-) movers are both kept: the test is on |vr_comp|
    const auto out =
        rt::classify_motion(frame({det(5.0, 1), det(-5.0, 2), det(-0.5, 3)}), cfg.motion_cfg);

    ASSERT_EQ(out.detections.size(), 3U);
}

TEST(MotionClassificationTest, DropsNearZeroDopplerInBothDirections)
{
    const auto out =
        rt::classify_motion(frame({det(0.0, 1), det(0.1, 2), det(-0.1, 3)}), cfg.motion_cfg);

    EXPECT_TRUE(out.detections.empty());
}

TEST(MotionClassificationTest, DropsNanDoppler)
{
    // a detection has to prove it is moving to be kept; NaN fails every comparison, so it can't
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const auto out = rt::classify_motion(frame({det(nan, 1), det(5.0, 2)}), cfg.motion_cfg);

    ASSERT_EQ(out.detections.size(), 1U);
    EXPECT_EQ(out.detections[0].sensor_id, 2);
}

TEST(MotionClassificationTest, ThresholdIsStrictlyGreaterThan)
{
    // exactly at the threshold is static; the next representable double above it is moving
    const double at = cfg.motion_cfg.min_moving_vr;
    const double above = std::nextafter(at, kInf);

    const auto out = rt::classify_motion(
        frame({det(at, 1), det(-at, 2), det(above, 3), det(-above, 4)}), cfg.motion_cfg);

    ASSERT_EQ(out.detections.size(), 2U);
    EXPECT_EQ(out.detections[0].sensor_id, 3);
    EXPECT_EQ(out.detections[1].sensor_id, 4);
}

TEST(MotionClassificationTest, KeepsOrderAndFieldsOfSurvivingDetections)
{
    const std::vector<rt::SeqDetection> in{
        det(-8.0, 1), det(0.05, 2), det(2.5, 3), det(-0.2, 4), det(0.9, 5),
    };

    const auto out = rt::classify_motion(frame(in), cfg.motion_cfg);

    ASSERT_EQ(out.detections.size(), 3U);
    expect_same_detection(out.detections[0], in[0]);
    expect_same_detection(out.detections[1], in[2]);
    expect_same_detection(out.detections[2], in[4]);
}

TEST(MotionClassificationTest, AllStaticFrameIsStillReleasedWithItsTimeAndPose)
{
    // the tracker needs every frame to predict and coast, even one with nothing moving
    const auto out = rt::classify_motion(frame({det(0.0, 1), det(-0.2, 2)}), cfg.motion_cfg);

    EXPECT_TRUE(out.detections.empty());
    EXPECT_EQ(out.frame_idx, 42);
    EXPECT_DOUBLE_EQ(out.frame_time, 3.15);
    EXPECT_DOUBLE_EQ(out.ego_state.t_s, 3.15);
    EXPECT_DOUBLE_EQ(out.ego_state.x_seq, 100.0);
    EXPECT_DOUBLE_EQ(out.ego_state.y_seq, 50.0);
    EXPECT_DOUBLE_EQ(out.ego_state.yaw_seq, 1.0);
    EXPECT_DOUBLE_EQ(out.ego_state.vx, 12.0);
    EXPECT_DOUBLE_EQ(out.ego_state.yaw_rate, 0.1);
}

TEST(MotionClassificationTest, EmptyFrameStaysEmpty)
{
    const auto out = rt::classify_motion(frame({}), cfg.motion_cfg);

    EXPECT_TRUE(out.detections.empty());
    EXPECT_EQ(out.frame_idx, 42);
}
