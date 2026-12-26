// Tests for scoring the tracker against the ground truth.
//
// API under test (include/rt/eval/metrics.hpp):
//   Scores score(const std::vector<TrackFrame>& tracks, const std::vector<TruthFrame>& truth)
//       truth[k] is frame k. Frames the tracker didn't output are skipped. Throws if the tracker
//       has a frame that isn't in truth
//
// The rules, for each frame:
//   - a track can be paired with an object up to 2 m away, one track per object
//   - last frame's pairs are kept while they are within 2 m, even if another track is closer
//   - the rest are paired to make the most pairs, then the smallest total distance
//   - an object without a track is missed, and a track without an object is false. A second track
//     on the same object is false too
//   - it's an id switch when an object is found by a different track than the last one to find it,
//     however long ago that was
//   - frames to find is 0 for an object found in the frame it first appears

#include "rt/eval/metrics.hpp"
#include "rt/eval/truth.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{

using rt::eval::score;
using rt::eval::Scores;

struct Object
{
    std::int64_t id{};
    double x{};
    double y{};
};

struct Track
{
    std::int64_t id{};
    double x{};
    double y{};
    std::size_t misses_in_a_row{};
};

// Builds up a sequence one frame at a time, then scores it.
class Sequence
{
  public:
    // a frame with these real objects, and these tracks from the tracker
    void frame(const std::vector<Object>& objects, const std::vector<Track>& tracks)
    {
        rt::TrackFrame out{};
        out.frame_idx = static_cast<std::int64_t>(truth_.size());
        for (const Track& t : tracks)
        {
            rt::TrackedObject obj{};
            obj.obj_id = t.id;
            obj.x_seq = t.x;
            obj.y_seq = t.y;
            obj.misses_in_a_row = t.misses_in_a_row;
            out.tracked_objs.push_back(obj);
        }
        tracks_.push_back(out);
        frame_without_output(objects);
    }

    // a frame with these real objects that the tracker didn't output
    void frame_without_output(const std::vector<Object>& objects)
    {
        rt::eval::TruthFrame real{};
        real.frame_idx = static_cast<std::int64_t>(truth_.size());
        for (const Object& o : objects)
        {
            rt::eval::TruthObject obj{};
            obj.obj_id = o.id;
            obj.x_seq = o.x;
            obj.y_seq = o.y;
            real.objs.push_back(obj);
        }
        truth_.push_back(real);
    }

    [[nodiscard]]
    Scores result() const
    {
        return score(tracks_, truth_);
    }

  private:
    std::vector<rt::TrackFrame> tracks_;
    std::vector<rt::eval::TruthFrame> truth_;
};

} // namespace

// ---- frames ----

TEST(Metrics, NothingToScore)
{
    const Scores s = score({}, {});
    EXPECT_EQ(s.frames, 0U);
    EXPECT_EQ(s.positions, 0U);
}

TEST(Metrics, CountsEmptyFrames)
{
    Sequence seq;
    seq.frame({}, {});
    seq.frame({}, {});

    const Scores s = seq.result();
    EXPECT_EQ(s.frames, 2U);
    EXPECT_EQ(s.positions, 0U);
    EXPECT_EQ(s.found, 0U);
    EXPECT_EQ(s.missed, 0U);
    EXPECT_EQ(s.false_live, 0U);
}

TEST(Metrics, SkipsFramesTheTrackerDidntOutput)
{
    // the object moves 50 m each frame, so comparing the wrong frames would find nothing
    Sequence seq;
    seq.frame_without_output({{7, 0.0}});
    seq.frame({{7, 50.0}}, {{1, 50.0}});
    seq.frame_without_output({{7, 100.0}});
    seq.frame({{7, 150.0}}, {{1, 150.0}});

    const Scores s = seq.result();
    EXPECT_EQ(s.frames, 2U);
    EXPECT_EQ(s.positions, 2U);
    EXPECT_EQ(s.found, 2U);
}

TEST(Metrics, ThrowsWhenAFrameHasNoTruth)
{
    std::vector<rt::TrackFrame> tracks(1);
    tracks[0].frame_idx = 3;
    EXPECT_THROW((void)score(tracks, std::vector<rt::eval::TruthFrame>(3)), std::runtime_error);
}

// ---- found, missed and false ----

TEST(Metrics, FindsAnObjectAndMeasuresTheError)
{
    // 0.6 m off in x and 0.8 in y is 1 m
    Sequence seq;
    seq.frame({{7, 10.0, 5.0}}, {{1, 10.6, 4.2}});

    const Scores s = seq.result();
    EXPECT_EQ(s.positions, 1U);
    EXPECT_EQ(s.found, 1U);
    EXPECT_EQ(s.missed, 0U);
    EXPECT_EQ(s.false_live, 0U);
    EXPECT_NEAR(s.sum_error, 1.0, 1e-9);
}

TEST(Metrics, TwoMetersIsTheLimit)
{
    Sequence near;
    near.frame({{7, 0.0}}, {{1, 1.99}});
    EXPECT_EQ(near.result().found, 1U);

    Sequence far;
    far.frame({{7, 0.0}}, {{1, 2.01}});
    const Scores s = far.result();
    EXPECT_EQ(s.found, 0U);
    EXPECT_EQ(s.missed, 1U);
    EXPECT_EQ(s.false_live, 1U);
    EXPECT_DOUBLE_EQ(s.sum_error, 0.0);
}

TEST(Metrics, SplitsFalseTracksIntoLiveAndCoasting)
{
    // three tracks on nothing. The one coasting on a real object isn't false
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.5, 0.0, 2}, {2, 40.0}, {3, 60.0, 0.0, 1}, {4, 80.0, 0.0, 4}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 1U);
    EXPECT_EQ(s.false_live, 1U);
    EXPECT_EQ(s.false_coasting, 2U);
}

TEST(Metrics, ASecondTrackOnAnObjectIsFalse)
{
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 1.0}, {2, 0.3}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 1U);
    EXPECT_EQ(s.false_live, 1U);
    EXPECT_NEAR(s.sum_error, 0.3, 1e-9); // the closer one gets it
}

TEST(Metrics, MakesTheMostPairs)
{
    // track 1 is closest to object 7, but only track 1 can reach object 8. Pairing the closest
    // first would leave 8 without a track
    Sequence seq;
    seq.frame({{7, 0.0}, {8, 2.2}}, {{1, 0.4}, {2, -1.5}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 2U);
    EXPECT_NEAR(s.sum_error, 1.8 + 1.5, 1e-9);
}

// ---- keeping pairs ----

TEST(Metrics, KeepsAPairWhenAnotherTrackIsCloser)
{
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}}, {{1, 1.0}, {2, 0.1}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 2U);
    EXPECT_EQ(s.id_switches, 0U);
    EXPECT_EQ(s.false_live, 1U);
    EXPECT_NEAR(s.sum_error, 1.0, 1e-9);
}

TEST(Metrics, KeepsPairsWhenTwoObjectsPassClose)
{
    // in the 2nd frame, swapping the tracks would be a smaller total distance
    Sequence seq;
    seq.frame({{7, 0.0}, {8, 1.5}}, {{1, 0.0}, {2, 1.5}});
    seq.frame({{7, 0.0}, {8, 1.5}}, {{1, 1.0}, {2, 0.6}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 4U);
    EXPECT_EQ(s.id_switches, 0U);
    EXPECT_NEAR(s.sum_error, 1.0 + 0.9, 1e-9);
}

TEST(Metrics, LetsGoOfAPairThatIsTooFarApart)
{
    // track 1 drifts away, and track 2 takes over
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}}, {{1, 2.5}, {2, 0.5}});

    const Scores s = seq.result();
    EXPECT_EQ(s.found, 2U);
    EXPECT_EQ(s.id_switches, 1U);
    EXPECT_EQ(s.false_live, 1U);
}

TEST(Metrics, OnlyKeepsPairsFromTheLastFrame)
{
    // track 1 had the object, but not in the last frame, so now the closest track gets it
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}}, {});
    seq.frame({{7, 0.0}}, {{1, 1.5}, {2, 0.2}});

    const Scores s = seq.result();
    EXPECT_EQ(s.id_switches, 1U);
    EXPECT_NEAR(s.sum_error, 0.2, 1e-9);
}

TEST(Metrics, TrackZeroIsNothingSpecial)
{
    // the tracker's first id is 0. The object had no track last frame, so the closest one gets it
    Sequence seq;
    seq.frame({{7, 0.0}}, {});
    seq.frame({{7, 0.0}}, {{0, 1.5}, {2, 0.2}});

    EXPECT_NEAR(seq.result().sum_error, 0.2, 1e-9);
}

TEST(Metrics, PairsNewOnesAroundKeptOnes)
{
    // 7 and 9 keep their tracks. 8 and 10 are new, and so are tracks 4 and 5, listed so that
    // positions among the leftovers don't match positions in the full lists
    Sequence seq;
    seq.frame({{7, 0.0}, {9, 40.0}}, {{1, 0.0}, {3, 40.0}});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}, {10, 60.0}},
              {{5, 60.4}, {1, 0.1}, {3, 40.2}, {4, 20.3}, {6, 80.0, 0.0, 1}});

    const Scores s = seq.result();
    EXPECT_EQ(s.positions, 6U);
    EXPECT_EQ(s.found, 6U);
    EXPECT_EQ(s.missed, 0U);
    EXPECT_EQ(s.id_switches, 0U);
    EXPECT_EQ(s.false_live, 0U);
    EXPECT_EQ(s.false_coasting, 1U);
    EXPECT_NEAR(s.sum_error, 0.1 + 0.2 + 0.3 + 0.4, 1e-9);
}

// ---- id switches ----

TEST(Metrics, CountsASwitchAfterAGap)
{
    // lost for two frames, then found by a new track. After that, the new track is the usual one
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}}, {});
    seq.frame({}, {});
    seq.frame({{7, 0.0}}, {{2, 0.0}});
    seq.frame({{7, 0.0}}, {{2, 0.0}});

    EXPECT_EQ(seq.result().id_switches, 1U);
}

TEST(Metrics, NoSwitchWhenTheSameTrackComesBack)
{
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}}, {});
    seq.frame({{7, 0.0}}, {{1, 0.0}});

    EXPECT_EQ(seq.result().id_switches, 0U);
}

// ---- time to find ----

TEST(Metrics, CountsFramesUntilAnObjectIsFirstFound)
{
    // 7 is found straight away, 8 appears in frame 1 and is found in frame 4, 9 never is. Losing
    // 7 and finding it again doesn't count
    Sequence seq;
    seq.frame({{7, 0.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}}, {});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}}, {{1, 0.0}});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}}, {{1, 0.0}, {2, 20.0}});
    seq.frame({{7, 0.0}, {8, 20.0}, {9, 40.0}}, {{1, 0.0}, {2, 20.0}});

    const Scores s = seq.result();
    EXPECT_EQ(s.objects_found, 2U);
    EXPECT_EQ(s.frames_to_find, 3U);
}

TEST(Metrics, CountsSkippedFramesInTheTimeToFind)
{
    // appears in frame 0 and is found in frame 3, with no output for the two between
    Sequence seq;
    seq.frame({{7, 0.0}}, {});
    seq.frame_without_output({{7, 0.0}});
    seq.frame_without_output({{7, 0.0}});
    seq.frame({{7, 0.0}}, {{1, 0.0}});

    EXPECT_EQ(seq.result().frames_to_find, 3U);
}

// ---- everything together ----

TEST(Metrics, ScoresTwoFramesWorkedOutByHand)
{
    // frame 1: the car's track changes from 1 to 4, and the bike's track is 3 m off
    Sequence seq;
    seq.frame({{7, 0.0}, {9, 10.0}}, {{1, 0.5}, {2, 10.4}, {3, 40.0}});
    seq.frame({{7, 1.0}, {9, 10.0}}, {{4, 1.2}, {2, 13.0}});

    const Scores s = seq.result();
    EXPECT_EQ(s.frames, 2U);
    EXPECT_EQ(s.positions, 4U);
    EXPECT_EQ(s.found, 3U);
    EXPECT_EQ(s.missed, 1U);
    EXPECT_EQ(s.false_live, 2U);
    EXPECT_EQ(s.false_coasting, 0U);
    EXPECT_EQ(s.id_switches, 1U);
    EXPECT_NEAR(s.sum_error, 0.5 + 0.4 + 0.2, 1e-9);
    EXPECT_EQ(s.objects_found, 2U);
    EXPECT_EQ(s.frames_to_find, 0U);
}

TEST(Metrics, ScoresALongRandomSequence)
{
    // 15 objects 30 m apart, so who belongs to whom is never in doubt and the right answer can be
    // counted while building it. Objects come and go, tracks get lost and replaced, false tracks
    // appear far away, and both lists are shuffled
    constexpr std::size_t kObjects = 15;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> offset(-1.0, 1.0);
    std::bernoulli_distribution there(0.9);
    std::bernoulli_distribution tracked(0.8);
    std::bernoulli_distribution replaced(0.05);
    std::bernoulli_distribution coasting(0.3);
    std::uniform_int_distribution<int> false_count(0, 4);

    std::vector<std::int64_t> track_of(kObjects);
    std::vector<std::int64_t> last_track(kObjects, -1);
    std::vector<std::int64_t> first_frame(kObjects, -1);
    std::int64_t next_track = 0;
    for (auto& id : track_of)
    {
        id = next_track++;
    }

    Sequence seq;
    Scores want{};
    for (std::int64_t k = 0; k < 300; ++k)
    {
        std::vector<Object> objects;
        std::vector<Track> tracks;
        for (std::size_t i = 0; i < kObjects; ++i)
        {
            if (!there(rng))
            {
                continue;
            }
            const Object obj{static_cast<std::int64_t>(100 + i), 30.0 * static_cast<double>(i),
                             0.1 * static_cast<double>(k)};
            objects.push_back(obj);
            ++want.positions;
            first_frame[i] = first_frame[i] < 0 ? k : first_frame[i];
            if (replaced(rng))
            {
                track_of[i] = next_track++;
            }
            if (!tracked(rng))
            {
                ++want.missed;
                continue;
            }
            const double dx = offset(rng);
            const double dy = offset(rng);
            tracks.push_back({track_of[i], obj.x + dx, obj.y + dy, coasting(rng) ? 1U : 0U});
            ++want.found;
            want.sum_error += std::hypot(dx, dy);
            if (last_track[i] < 0)
            {
                ++want.objects_found;
                want.frames_to_find += static_cast<std::uint64_t>(k - first_frame[i]);
            }
            else if (last_track[i] != track_of[i])
            {
                ++want.id_switches;
            }
            last_track[i] = track_of[i];
        }
        for (int n = false_count(rng); n > 0; --n)
        {
            const bool is_coasting = coasting(rng);
            tracks.push_back({next_track++, 30.0 * n, -500.0, is_coasting ? 2U : 0U});
            ++(is_coasting ? want.false_coasting : want.false_live);
        }
        std::ranges::shuffle(objects, rng);
        std::ranges::shuffle(tracks, rng);
        seq.frame(objects, tracks);
        ++want.frames;
    }

    const Scores s = seq.result();
    EXPECT_EQ(s.frames, want.frames);
    EXPECT_EQ(s.positions, want.positions);
    EXPECT_EQ(s.found, want.found);
    EXPECT_EQ(s.missed, want.missed);
    EXPECT_EQ(s.false_live, want.false_live);
    EXPECT_EQ(s.false_coasting, want.false_coasting);
    EXPECT_EQ(s.id_switches, want.id_switches);
    EXPECT_NEAR(s.sum_error, want.sum_error, 1e-6);
    EXPECT_EQ(s.objects_found, want.objects_found);
    EXPECT_EQ(s.frames_to_find, want.frames_to_find);
}
