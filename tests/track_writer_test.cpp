// Tests for saving tracks to a CSV file.
//
// API under test, in rt (include/rt/io/track_writer.hpp):
//   void write_tracks(std::ostream& out, const std::vector<TrackFrame>& frames)
//
// The rules:
//   - a header row first, even when there are no tracks
//   - then one row per track per frame, in the order given
//   - time, position and velocity have 3 decimals, never scientific notation
//   - every row ends with a newline, and there are no spaces

#include "rt/io/track_writer.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{

const std::string kHeader = "frame_idx,time_s,track_id,x_seq,y_seq,vx,vy,misses_in_a_row\n";

// what write_tracks writes, as text
std::string written(const std::vector<rt::TrackFrame>& frames)
{
    std::ostringstream out;
    rt::write_tracks(out, frames);
    return out.str();
}

rt::TrackFrame make_frame(std::int64_t frame_idx, double frame_time,
                          std::vector<rt::TrackedObject> objs)
{
    rt::TrackFrame frame{};
    frame.frame_idx = frame_idx;
    frame.frame_time = frame_time;
    frame.tracked_objs = std::move(objs);
    return frame;
}

rt::TrackedObject make_track(std::int64_t obj_id)
{
    return rt::TrackedObject{
        .obj_id = obj_id, .x_seq = 1.0, .y_seq = 2.0, .vx = 3.0, .vy = 4.0, .misses_in_a_row = 0};
}

TEST(TrackWriter, NoFramesWritesOnlyTheHeader)
{
    EXPECT_EQ(written({}), kHeader);
}

// every value is different, so a swapped column shows up
TEST(TrackWriter, WritesEachValueInItsColumn)
{
    const rt::TrackedObject track{.obj_id = 42,
                                  .x_seq = 10.5,
                                  .y_seq = -20.25,
                                  .vx = 3.125,
                                  .vy = -4.75,
                                  .misses_in_a_row = 2};

    EXPECT_EQ(written({make_frame(7, 0.562, {track})}),
              kHeader + "7,0.562,42,10.500,-20.250,3.125,-4.750,2\n");
}

TEST(TrackWriter, WritesOneRowPerTrackInOrder)
{
    const auto frame = make_frame(3, 0.25, {make_track(9), make_track(0), make_track(5)});

    EXPECT_EQ(written({frame}), kHeader + "3,0.250,9,1.000,2.000,3.000,4.000,0\n"
                                          "3,0.250,0,1.000,2.000,3.000,4.000,0\n"
                                          "3,0.250,5,1.000,2.000,3.000,4.000,0\n");
}

// a track is written again in every frame it's in, and the header isn't repeated
TEST(TrackWriter, WritesEveryFrame)
{
    const std::vector<rt::TrackFrame> frames{
        make_frame(3, 0.25, {make_track(1)}),
        make_frame(4, 0.325, {make_track(1), make_track(2)}),
    };

    EXPECT_EQ(written(frames), kHeader + "3,0.250,1,1.000,2.000,3.000,4.000,0\n"
                                         "4,0.325,1,1.000,2.000,3.000,4.000,0\n"
                                         "4,0.325,2,1.000,2.000,3.000,4.000,0\n");
}

// the row uses the frame's own number, not its place in the list
TEST(TrackWriter, FramesWithoutTracksWriteNothing)
{
    const std::vector<rt::TrackFrame> frames{
        make_frame(0, 0.037, {}),
        make_frame(1, 0.112, {}),
        make_frame(2, 0.187, {make_track(1)}),
        make_frame(3, 0.262, {}),
    };

    EXPECT_EQ(written(frames), kHeader + "2,0.187,1,1.000,2.000,3.000,4.000,0\n");
}

TEST(TrackWriter, RoundsToThreeDecimals)
{
    auto track = make_track(1);
    track.x_seq = 1.23456;
    track.y_seq = -1.23456;
    track.vx = 0.0004;
    track.vy = 9.9996;

    EXPECT_EQ(written({make_frame(0, 1.00049, {track})}),
              kHeader + "0,1.000,1,1.235,-1.235,0.000,10.000,0\n");
}

// streams switch to scientific notation or drop digits on numbers like these by default
TEST(TrackWriter, LargeNumbersKeepTheirDigits)
{
    auto track = make_track(3'000'000'000);
    track.x_seq = 1234567.125;
    track.y_seq = -9876543.25;

    EXPECT_EQ(written({make_frame(1'000'000, 75000.5, {track})}),
              kHeader + "1000000,75000.500,3000000000,1234567.125,-9876543.250,3.000,4.000,0\n");
}

} // namespace
