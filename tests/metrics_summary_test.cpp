// Tests for turning scores into the final numbers.
//
// API under test (include/rt/eval/metrics.hpp):
//   Scores& operator+=(Scores& total, const Scores& s)   adds every count, to combine sequences
//   double recall(const Scores& s)                found / positions
//   double false_per_frame(const Scores& s)       all false tracks, live and coasting / frames
//   double mean_error(const Scores& s)            sum_error / found, meters
//   double mean_frames_to_find(const Scores& s)   frames_to_find / objects_found
//   double mota(const Scores& s)                  1 - (missed + all false + id_switches) /
//   positions
//
// If there is nothing to divide by, the result is NaN. 0 would look like a real, terrible (or
// perfect) score

#include "rt/eval/metrics.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace
{

using rt::eval::Scores;

// every value is different, so mixing two up shows
constexpr Scores kScores{
    .frames = 50,
    .positions = 200,
    .found = 150,
    .missed = 50,
    .false_live = 20,
    .false_coasting = 15,
    .id_switches = 5,
    .sum_error = 60.0,
    .objects_found = 8,
    .frames_to_find = 36,
};

} // namespace

// ---- adding ----

TEST(MetricsSummary, AddsEveryCount)
{
    constexpr Scores kOther{
        .frames = 1,
        .positions = 2,
        .found = 3,
        .missed = 4,
        .false_live = 5,
        .false_coasting = 6,
        .id_switches = 7,
        .sum_error = 8.5,
        .objects_found = 9,
        .frames_to_find = 10,
    };
    Scores total = kScores;
    total += kOther;

    EXPECT_EQ(total.frames, 51U);
    EXPECT_EQ(total.positions, 202U);
    EXPECT_EQ(total.found, 153U);
    EXPECT_EQ(total.missed, 54U);
    EXPECT_EQ(total.false_live, 25U);
    EXPECT_EQ(total.false_coasting, 21U);
    EXPECT_EQ(total.id_switches, 12U);
    EXPECT_DOUBLE_EQ(total.sum_error, 68.5);
    EXPECT_EQ(total.objects_found, 17U);
    EXPECT_EQ(total.frames_to_find, 46U);
}

TEST(MetricsSummary, CanBeAddedInAChain)
{
    // += gives back the total itself, not a copy
    Scores total{};
    (total += kScores) += kScores;
    EXPECT_EQ(total.frames, 100U);
}

TEST(MetricsSummary, LongSequencesCountForMore)
{
    // 90 of 100 and 0 of 10 is 90 of 110, not the average of 90% and 0%
    Scores total{};
    total += Scores{.positions = 100, .found = 90, .missed = 10};
    total += Scores{.positions = 10, .missed = 10};
    EXPECT_DOUBLE_EQ(rt::eval::recall(total), 90.0 / 110.0);
}

// ---- final numbers ----

TEST(MetricsSummary, Recall)
{
    EXPECT_DOUBLE_EQ(rt::eval::recall(kScores), 0.75);
}

TEST(MetricsSummary, FalsePerFrame)
{
    EXPECT_DOUBLE_EQ(rt::eval::false_per_frame(kScores), 0.7); // 35 in 50 frames
}

TEST(MetricsSummary, MeanError)
{
    EXPECT_DOUBLE_EQ(rt::eval::mean_error(kScores), 0.4);
}

TEST(MetricsSummary, MeanFramesToFind)
{
    EXPECT_DOUBLE_EQ(rt::eval::mean_frames_to_find(kScores), 4.5);
}

TEST(MetricsSummary, Mota)
{
    EXPECT_DOUBLE_EQ(rt::eval::mota(kScores), 0.55); // 1 - 90 / 200
}

TEST(MetricsSummary, MotaCanBeNegative)
{
    // more mistakes than objects. The counts are unsigned, so subtracting them can wrap around to
    // a huge number
    constexpr Scores kBad{.positions = 10, .missed = 10, .false_live = 25, .id_switches = 0};
    EXPECT_DOUBLE_EQ(rt::eval::mota(kBad), -2.5);
}

TEST(MetricsSummary, NothingToMeasureIsNan)
{
    const Scores empty{};
    EXPECT_TRUE(std::isnan(rt::eval::recall(empty)));
    EXPECT_TRUE(std::isnan(rt::eval::false_per_frame(empty)));
    EXPECT_TRUE(std::isnan(rt::eval::mean_error(empty)));
    EXPECT_TRUE(std::isnan(rt::eval::mean_frames_to_find(empty)));
    EXPECT_TRUE(std::isnan(rt::eval::mota(empty)));
}

TEST(MetricsSummary, FalseTracksWithNoObjectsIsNanToo)
{
    // a real case: a sequence with nothing in it, where the tracker still reports things
    constexpr Scores kOnlyFalse{.frames = 10, .false_live = 4};
    EXPECT_TRUE(std::isnan(rt::eval::mota(kOnlyFalse)));
    EXPECT_DOUBLE_EQ(rt::eval::false_per_frame(kOnlyFalse), 0.4);
}
