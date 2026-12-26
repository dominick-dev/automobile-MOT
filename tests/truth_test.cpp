// Tests for the ground truth: where each labeled object was in every frame
// (docs/conventions.md, "Run mode vs. eval mode").
//
// API under test (include/rt/eval/truth.hpp):
//   std::vector<TruthFrame> build_ground_truth(const std::vector<TruthDetection>& dets)
//       dets is every labeled radar point in a sequence, static ones included, in time order.
//       Throws if it isn't in time order
//
// The rules:
//   - frames are the pipeline's: 75 ms each, starting at the first point of any kind
//   - there is one TruthFrame for every frame up to the last point, so frame k is at index k
//   - static points (label 11) and points without a finite position are not objects
//   - an object is at the average position of its points in that frame
//   - if it has no points for up to 10 frames, it is placed on a straight line between the frames
//     either side, and marked as filled. Longer gaps stay empty

#include "rt/eval/truth.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{

using rt::eval::build_ground_truth;
using rt::eval::TruthDetection;
using rt::eval::TruthFrame;
using rt::eval::TruthObject;

// one frame, in microseconds
constexpr std::int64_t kFrameUs = 75'000;

// real sequences don't start at 0
constexpr std::int64_t kStartUs = 1'234'567;

constexpr int kCar = 0;
constexpr int kPedestrian = 7;
constexpr int kStatic = 11;

// one point, at a time in microseconds after the start
TruthDetection point_at(std::int64_t us, int id, double x, double y = 0.0, int label = kCar)
{
    TruthDetection d{};
    d.t_us = kStartUs + us;
    d.x_seq = x;
    d.y_seq = y;
    d.track_id = id;
    d.label_id = label;
    return d;
}

// one point in the middle of a frame
TruthDetection point(std::int64_t frame, int id, double x, double y = 0.0, int label = kCar)
{
    return point_at((frame * kFrameUs) + (kFrameUs / 2), id, x, y, label);
}

// a static point at the very start, so that frame 0 begins there
TruthDetection start()
{
    return point_at(0, 0, 0.0, 0.0, kStatic);
}

// how many times the object is in the frame
std::size_t count(const TruthFrame& frame, int id)
{
    return static_cast<std::size_t>(std::ranges::count(frame.objs, id, &TruthObject::obj_id));
}

// the object in the frame. Fails the test if it isn't there exactly once
TruthObject object(const TruthFrame& frame, int id)
{
    if (count(frame, id) != 1)
    {
        ADD_FAILURE() << "object " << id << " is in frame " << frame.frame_idx << " "
                      << count(frame, id) << " times";
        return {};
    }
    return *std::ranges::find(frame.objs, id, &TruthObject::obj_id);
}

} // namespace

// ---- frames ----

TEST(GroundTruth, NoPointsGivesNoFrames)
{
    EXPECT_TRUE(build_ground_truth({}).empty());
}

TEST(GroundTruth, NumbersEveryFrameEvenEmptyOnes)
{
    // points in frames 0 and 4 only
    const auto frames = build_ground_truth({start(), point(4, 1, 0.0)});

    ASSERT_EQ(frames.size(), 5U);
    for (std::size_t k = 0; k < frames.size(); ++k)
    {
        EXPECT_EQ(frames[k].frame_idx, static_cast<std::int64_t>(k));
    }
    EXPECT_TRUE(frames[0].objs.empty());
    EXPECT_EQ(frames[4].objs.size(), 1U);
}

TEST(GroundTruth, FrameStartsAtItsFirstMicrosecond)
{
    // the last moment of frame 0, then the first of frame 1
    const auto frames =
        build_ground_truth({start(), point_at(kFrameUs - 1, 1, 0.0), point_at(kFrameUs, 2, 0.0)});

    ASSERT_EQ(frames.size(), 2U);
    EXPECT_EQ(count(frames[0], 1), 1U);
    EXPECT_EQ(count(frames[0], 2), 0U);
    EXPECT_EQ(count(frames[1], 1), 0U);
    EXPECT_EQ(count(frames[1], 2), 1U);
}

TEST(GroundTruth, StaticPointsStillSetTheFrames)
{
    // the first and last points are static. Leaving them out too early would shift the car into
    // frame 0 and lose the last frame
    const auto frames =
        build_ground_truth({start(), point(3, 1, 0.0), point(5, 0, 0.0, 0.0, kStatic)});

    ASSERT_EQ(frames.size(), 6U);
    EXPECT_EQ(count(frames[3], 1), 1U);
}

TEST(GroundTruth, ThrowsWhenPointsAreOutOfOrder)
{
    // the middle point is later than the last one, so its frame wouldn't exist
    EXPECT_THROW((void)build_ground_truth({start(), point(50, 1, 0.0), point(1, 1, 0.0)}),
                 std::runtime_error);

    // points at the same time are fine, one scan has many
    EXPECT_NO_THROW((void)build_ground_truth({start(), point(1, 1, 0.0), point(1, 2, 5.0)}));
}

// ---- objects ----

TEST(GroundTruth, LeavesOutStaticPoints)
{
    const auto frames =
        build_ground_truth({start(), point(0, 5, 1.0, 1.0, kStatic), point(0, 6, 2.0)});

    ASSERT_EQ(frames.size(), 1U);
    ASSERT_EQ(frames[0].objs.size(), 1U);
    EXPECT_EQ(frames[0].objs[0].obj_id, 6);
}

TEST(GroundTruth, AveragesAnObjectsPoints)
{
    const auto frames = build_ground_truth(
        {start(), point(0, 1, 20.0, 1.0), point(0, 1, 21.0, 2.0), point(0, 1, 25.0, 6.0)});

    ASSERT_EQ(frames.size(), 1U);
    ASSERT_EQ(frames[0].objs.size(), 1U);
    const auto obj = object(frames[0], 1);
    EXPECT_DOUBLE_EQ(obj.x_seq, 22.0);
    EXPECT_DOUBLE_EQ(obj.y_seq, 3.0);
    EXPECT_FALSE(obj.filled);
}

TEST(GroundTruth, KeepsObjectsApart)
{
    // two objects with their points mixed together
    const auto frames = build_ground_truth({
        start(),
        point(0, 1, 10.0, 1.0),
        point(0, 2, -4.0, 8.0, kPedestrian),
        point(0, 1, 12.0, 3.0),
        point(0, 2, -6.0, 6.0, kPedestrian),
    });

    ASSERT_EQ(frames.size(), 1U);
    ASSERT_EQ(frames[0].objs.size(), 2U);
    const auto car = object(frames[0], 1);
    EXPECT_DOUBLE_EQ(car.x_seq, 11.0);
    EXPECT_DOUBLE_EQ(car.y_seq, 2.0);
    EXPECT_EQ(car.obj_class, kCar);
    const auto pedestrian = object(frames[0], 2);
    EXPECT_DOUBLE_EQ(pedestrian.x_seq, -5.0);
    EXPECT_DOUBLE_EQ(pedestrian.y_seq, 7.0);
    EXPECT_EQ(pedestrian.obj_class, kPedestrian);
}

TEST(GroundTruth, SkipsPointsWithoutAPosition)
{
    // the dataset has some NaN positions near the end of a few sequences
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    const auto frames = build_ground_truth(
        {start(), point(0, 1, 3.0, 4.0), point(0, 1, kNan, kNan), point(0, 2, 1.0, kNan)});

    ASSERT_EQ(frames.size(), 1U);
    ASSERT_EQ(frames[0].objs.size(), 1U);
    EXPECT_DOUBLE_EQ(object(frames[0], 1).x_seq, 3.0);
    EXPECT_DOUBLE_EQ(object(frames[0], 1).y_seq, 4.0);
}

// ---- filling gaps ----

TEST(GroundTruth, FillsAGapWithAStraightLine)
{
    // seen in frames 0 and 4, a quarter of the way further each frame
    const auto frames = build_ground_truth(
        {start(), point(0, 1, 10.0, 8.0, kPedestrian), point(4, 1, 18.0, 4.0, kPedestrian)});

    ASSERT_EQ(frames.size(), 5U);
    for (int k = 0; k <= 4; ++k)
    {
        SCOPED_TRACE(k);
        const auto obj = object(frames[static_cast<std::size_t>(k)], 1);
        EXPECT_DOUBLE_EQ(obj.x_seq, 10.0 + (2.0 * k));
        EXPECT_DOUBLE_EQ(obj.y_seq, 8.0 - (1.0 * k));
        EXPECT_EQ(obj.obj_class, kPedestrian);
        EXPECT_EQ(obj.filled, k != 0 && k != 4);
    }
}

TEST(GroundTruth, FillsFromAveragePositions)
{
    // averages 1 in frame 0 and 5 in frame 2, so 3 in between
    const auto frames = build_ground_truth(
        {start(), point(0, 1, 0.0), point(0, 1, 2.0), point(2, 1, 4.0), point(2, 1, 6.0)});

    ASSERT_EQ(frames.size(), 3U);
    EXPECT_DOUBLE_EQ(object(frames[1], 1).x_seq, 3.0);
}

TEST(GroundTruth, FillsTenMissingFramesButNotEleven)
{
    const auto ten = build_ground_truth({start(), point(0, 1, 0.0), point(11, 1, 11.0)});
    ASSERT_EQ(ten.size(), 12U);
    for (std::size_t k = 1; k <= 10; ++k)
    {
        EXPECT_EQ(count(ten[k], 1), 1U) << "frame " << k;
    }

    const auto eleven = build_ground_truth({start(), point(0, 1, 0.0), point(12, 1, 12.0)});
    ASSERT_EQ(eleven.size(), 13U);
    for (std::size_t k = 1; k <= 11; ++k)
    {
        EXPECT_EQ(count(eleven[k], 1), 0U) << "frame " << k;
    }
    EXPECT_EQ(count(eleven[0], 1), 1U);
    EXPECT_EQ(count(eleven[12], 1), 1U);
}

TEST(GroundTruth, DoesntFillBeforeAnObjectAppearsOrAfterItLeaves)
{
    // object 1 is only in frames 3 and 5, object 2 is there from start to end
    const auto frames = build_ground_truth(
        {start(), point(0, 2, 50.0), point(3, 1, 0.0), point(5, 1, 0.0), point(8, 2, 50.0)});

    ASSERT_EQ(frames.size(), 9U);
    for (std::size_t k = 0; k < frames.size(); ++k)
    {
        SCOPED_TRACE(k);
        EXPECT_EQ(count(frames[k], 1), k >= 3 && k <= 5 ? 1U : 0U);
        EXPECT_EQ(count(frames[k], 2), 1U);
    }
}

TEST(GroundTruth, FillsEachObjectsGapsOnItsOwn)
{
    // object 1 has two gaps, and object 2 has a different one overlapping both
    const auto frames =
        build_ground_truth({start(), point(0, 1, 0.0), point(1, 2, 100.0), point(2, 1, 4.0),
                            point(4, 1, 0.0), point(5, 2, 140.0)});

    ASSERT_EQ(frames.size(), 6U);
    EXPECT_DOUBLE_EQ(object(frames[1], 1).x_seq, 2.0);
    EXPECT_DOUBLE_EQ(object(frames[3], 1).x_seq, 2.0);
    EXPECT_DOUBLE_EQ(object(frames[2], 2).x_seq, 110.0);
    EXPECT_DOUBLE_EQ(object(frames[3], 2).x_seq, 120.0);
    EXPECT_DOUBLE_EQ(object(frames[4], 2).x_seq, 130.0);
}

// ---- everything together ----

TEST(GroundTruth, FollowsManyObjectsWithGaps)
{
    // 20 objects at constant velocity for 200 frames, each missing about 1 frame in 3. A straight
    // line fills those exactly, so every position must be on the object's path
    constexpr int kObjects = 20;
    constexpr int kFrames = 200;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> pos(-100.0, 100.0);
    std::uniform_real_distribution<double> step(-2.0, 2.0);
    std::bernoulli_distribution seen(0.67);

    struct Path
    {
        double x{};
        double y{};
        double dx{};
        double dy{};
    };
    std::vector<Path> paths;
    for (int i = 0; i < kObjects; ++i)
    {
        paths.push_back({pos(rng), pos(rng), step(rng), step(rng)});
    }

    // was[i][k]: object i had points in frame k
    std::vector<std::vector<bool>> was(kObjects, std::vector<bool>(kFrames));
    std::vector<TruthDetection> dets{start()};
    for (int k = 0; k < kFrames; ++k)
    {
        for (int i = 0; i < kObjects; ++i)
        {
            if (k == 0 || k == kFrames - 1 || seen(rng))
            {
                const Path& p = paths[static_cast<std::size_t>(i)];
                const double x = p.x + (p.dx * k);
                const double y = p.y + (p.dy * k);
                // two points either side of the true position
                dets.push_back(point(k, i, x - 0.5, y + 1.0));
                dets.push_back(point(k, i, x + 0.5, y - 1.0));
                was[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = true;
            }
        }
    }

    const auto frames = build_ground_truth(dets);
    ASSERT_EQ(frames.size(), static_cast<std::size_t>(kFrames));
    for (int k = 0; k < kFrames; ++k)
    {
        SCOPED_TRACE(k);
        const TruthFrame& frame = frames[static_cast<std::size_t>(k)];
        ASSERT_EQ(frame.objs.size(), static_cast<std::size_t>(kObjects));
        for (int i = 0; i < kObjects; ++i)
        {
            const Path& p = paths[static_cast<std::size_t>(i)];
            const auto obj = object(frame, i);
            EXPECT_NEAR(obj.x_seq, p.x + (p.dx * k), 1e-9);
            EXPECT_NEAR(obj.y_seq, p.y + (p.dy * k), 1e-9);
            EXPECT_EQ(obj.filled, !was[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
        }
    }
}
