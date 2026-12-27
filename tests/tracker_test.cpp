// Tests for the tracker: following clusters over time (docs/conventions.md, "Tracking").
//
// API under test (include/rt/track/tracker.hpp):
//   class rt::Tracker
//       explicit Tracker(const TrackerConfig& cfg)
//       TrackFrame process(const ClusterFrame& frame)     call once per frame, in time order
//
// The rules, with the default 4-of-5 confirmation and deletion at 5 misses:
//   - a cluster no track claims starts a tentative track, and counts as its first hit
//   - 4 hits confirm it. A 2nd miss before that deletes it, since 4 of 5 is out of reach
//   - a confirmed track is deleted on its 5th miss in a row
//   - only confirmed tracks are reported, including ones coasting through misses
//
// Everything is tested through what process returns, so the class can be arranged in any way.

#include "rt/configs.hpp"
#include "rt/track/kalman_filter.hpp"
#include "rt/track/tracker.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{

// one frame, 75 ms
constexpr double kDt = 0.075;

// the starting values in docs/conventions.md, "Tracking"
constexpr rt::TrackerConfig kDefaultCfg{
    .sigma_accel = 2.5,
    .sigma_pos = 0.3,
    .sigma_vel_init = 10.0,
    .gate_threshold = 9.21,
    // so noisy that radar speed changes nothing, it's tested in doppler_test.cpp
    .sigma_doppler = 1e6,
    .doppler_gate = 9.0,
    .confirm_hits = 4,
    .confirm_window = 5,
    .misses_before_delete = 5,
};

struct Pos
{
    double x{};
    double y{};
};

// Feeds a tracker one frame at a time, keeping the frame index and time.
class Scene
{
  public:
    explicit Scene(const rt::TrackerConfig& cfg = kDefaultCfg) : tracker_(cfg)
    {
    }

    // processes one frame with a cluster at each position, dt after the last one
    rt::TrackFrame step(const std::vector<Pos>& clusters, double dt = kDt)
    {
        t_ += dt;
        rt::ClusterFrame frame{};
        frame.frame_idx = idx_++;
        frame.frame_time = t_;
        for (const Pos& p : clusters)
        {
            rt::Cluster c{};
            c.t_s = t_;
            c.seq_x = p.x;
            c.seq_y = p.y;
            frame.clusters.push_back(c);
        }
        return tracker_.process(frame);
    }

    // processes one frame per letter: H has a cluster at p, M has none. Returns the last frame
    rt::TrackFrame play(std::string_view hits, Pos p = {})
    {
        rt::TrackFrame out{};
        for (const char c : hits)
        {
            out = step(c == 'H' ? std::vector<Pos>{p} : std::vector<Pos>{});
        }
        return out;
    }

    // seconds, the time of the last frame
    [[nodiscard]]
    double time() const
    {
        return t_;
    }

  private:
    rt::Tracker tracker_;
    std::int64_t idx_{};
    double t_{};
};

// the reported object closest to p. Fails the test if nothing is within 1 m
rt::TrackedObject object_near(const rt::TrackFrame& frame, Pos p)
{
    const auto dist = [p](const rt::TrackedObject& o)
    { return std::hypot(o.x_seq - p.x, o.y_seq - p.y); };
    const auto it = std::ranges::min_element(frame.tracked_objs, {}, dist);
    if (it == frame.tracked_objs.end() || dist(*it) > 1.0)
    {
        ADD_FAILURE() << "no tracked object near (" << p.x << ", " << p.y << ")";
        return {.obj_id = -1};
    }
    return *it;
}

} // namespace

// ---- frame info ----

TEST(Tracker, EmptyFrameReportsNothing)
{
    Scene scene;
    EXPECT_TRUE(scene.step({}).tracked_objs.empty());
}

TEST(Tracker, PassesFrameInfoThrough)
{
    rt::ClusterFrame frame{};
    frame.frame_idx = 42;
    frame.frame_time = 3.15;
    frame.ego_state = {.t_s = 3.15, .x_seq = 10.0, .y_seq = -4.0, .yaw_seq = 0.5, .vx = 8.0};

    rt::Tracker tracker(kDefaultCfg);
    const auto out = tracker.process(frame);

    EXPECT_EQ(out.frame_idx, 42);
    EXPECT_DOUBLE_EQ(out.frame_time, 3.15);
    EXPECT_DOUBLE_EQ(out.ego_state.x_seq, 10.0);
    EXPECT_DOUBLE_EQ(out.ego_state.y_seq, -4.0);
    EXPECT_DOUBLE_EQ(out.ego_state.yaw_seq, 0.5);
    EXPECT_DOUBLE_EQ(out.ego_state.vx, 8.0);
}

// ---- confirming ----

TEST(Tracker, ConfirmsOnTheFourthHit)
{
    Scene scene;
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_EQ(scene.play("H").tracked_objs.size(), 1U);
}

TEST(Tracker, ConfirmsWithOneMissInTheWindow)
{
    for (const std::string_view hits : {"HMHH", "HHMH", "HHHM"})
    {
        SCOPED_TRACE(hits);
        Scene scene;
        EXPECT_TRUE(scene.play(hits).tracked_objs.empty());
        EXPECT_EQ(scene.play("H").tracked_objs.size(), 1U);
    }
}

TEST(Tracker, DeletesTentativeTrackOnceItCantBeConfirmed)
{
    // the 2nd miss deletes the track even though the misses aren't in a row, so the hits after it
    // belong to a new track, which needs 4 of its own. If the old track had been kept, its 4th hit
    // would confirm it on frame 6
    Scene scene;
    EXPECT_TRUE(scene.play("HMHM").tracked_objs.empty());
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_TRUE(scene.play("H").tracked_objs.empty());
    EXPECT_EQ(scene.play("H").tracked_objs.size(), 1U);
}

TEST(Tracker, UsesTheConfiguredConfirmationRule)
{
    // 2 of 4: up to 2 misses are allowed
    rt::TrackerConfig cfg = kDefaultCfg;
    cfg.confirm_hits = 2;
    cfg.confirm_window = 4;

    Scene scene(cfg);
    EXPECT_TRUE(scene.play("HMM").tracked_objs.empty());
    EXPECT_EQ(scene.play("H").tracked_objs.size(), 1U);
}

TEST(Tracker, OneOfOneConfirmsStraightAway)
{
    rt::TrackerConfig cfg = kDefaultCfg;
    cfg.confirm_hits = 1;
    cfg.confirm_window = 1;

    Scene scene(cfg);
    const auto out = scene.step({{3.0, -2.0}});

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_DOUBLE_EQ(out.tracked_objs[0].x_seq, 3.0);
    EXPECT_DOUBLE_EQ(out.tracked_objs[0].y_seq, -2.0);
    EXPECT_DOUBLE_EQ(out.tracked_objs[0].vx, 0.0);
    EXPECT_DOUBLE_EQ(out.tracked_objs[0].vy, 0.0);
    EXPECT_EQ(out.tracked_objs[0].misses_in_a_row, 0U);
}

// ---- coasting and deleting ----

TEST(Tracker, ConfirmedTrackCoastsThenIsDeletedOnTheFifthMiss)
{
    Scene scene;
    const auto id = object_near(scene.play("HHHH"), {}).obj_id;

    for (std::size_t miss = 1; miss <= 4; ++miss)
    {
        SCOPED_TRACE(miss);
        const auto obj = object_near(scene.play("M"), {});
        EXPECT_EQ(obj.obj_id, id);
        EXPECT_EQ(obj.misses_in_a_row, miss);
    }
    EXPECT_TRUE(scene.play("M").tracked_objs.empty());
}

TEST(Tracker, AHitResetsTheMissCount)
{
    // 8 misses in total, but never 5 in a row
    Scene scene;
    const auto id = object_near(scene.play("HHHH"), {}).obj_id;

    const auto after_hit = object_near(scene.play("MMMMH"), {});
    EXPECT_EQ(after_hit.obj_id, id);
    EXPECT_EQ(after_hit.misses_in_a_row, 0U);

    const auto after_more_misses = object_near(scene.play("MMMM"), {});
    EXPECT_EQ(after_more_misses.obj_id, id);
    EXPECT_EQ(after_more_misses.misses_in_a_row, 4U);
}

TEST(Tracker, UsesTheConfiguredMissLimit)
{
    rt::TrackerConfig cfg = kDefaultCfg;
    cfg.misses_before_delete = 2;

    Scene scene(cfg);
    EXPECT_EQ(scene.play("HHHHM").tracked_objs.size(), 1U);
    EXPECT_TRUE(scene.play("M").tracked_objs.empty());
}

TEST(Tracker, CoastingFollowsTheVelocity)
{
    // 10 m/s along x and -4 along y for 20 frames, then no clusters
    Scene scene;
    for (int k = 0; k < 20; ++k)
    {
        const double t = scene.time() + kDt;
        scene.step({{10.0 * t, -4.0 * t}});
    }
    rt::TrackFrame out{};
    for (int k = 0; k < 3; ++k)
    {
        out = scene.step({});
    }

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_NEAR(out.tracked_objs[0].x_seq, 10.0 * scene.time(), 0.1);
    EXPECT_NEAR(out.tracked_objs[0].y_seq, -4.0 * scene.time(), 0.1);
}

// ---- estimates ----

TEST(Tracker, EstimatesPositionAndVelocity)
{
    // 25 m/s, so the 2nd cluster is 1.9 m from the first, while the velocity is still unknown
    Scene scene;
    rt::TrackFrame out{};
    for (int k = 0; k < 20; ++k)
    {
        const double t = scene.time() + kDt;
        out = scene.step({{5.0 + 20.0 * t, 2.0 - 15.0 * t}});
    }

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    const auto& obj = out.tracked_objs[0];
    EXPECT_NEAR(obj.x_seq, 5.0 + 20.0 * scene.time(), 0.05);
    EXPECT_NEAR(obj.y_seq, 2.0 - 15.0 * scene.time(), 0.05);
    EXPECT_NEAR(obj.vx, 20.0, 0.2);
    EXPECT_NEAR(obj.vy, -15.0, 0.2);
}

TEST(Tracker, UsesTheFrameTimeNotAFixedStep)
{
    // frames 75 ms apart, except every 3rd, which is 150 ms after the one before
    Scene scene;
    rt::TrackFrame out{};
    for (int k = 0; k < 30; ++k)
    {
        const double dt = k % 3 == 2 ? 2.0 * kDt : kDt;
        out = scene.step({{12.0 * (scene.time() + dt), 0.0}}, dt);
    }

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_NEAR(out.tracked_objs[0].x_seq, 12.0 * scene.time(), 0.05);
    EXPECT_NEAR(out.tracked_objs[0].vx, 12.0, 0.1);
}

TEST(Tracker, ThrowsWhenTimeGoesBackwards)
{
    Scene scene;
    scene.play("HH");
    EXPECT_THROW(scene.step({{0.0, 0.0}}, -kDt), std::runtime_error);
}

// ---- matching ----

TEST(Tracker, ClusterOutsideTheGateIsNotMatched)
{
    // a cluster 4 m from a track that has settled at the origin is something else: the track
    // coasts where it was, and the cluster starts its own
    Scene scene;
    const auto id = object_near(scene.play("HHHHHHHHHH"), {}).obj_id;
    const auto out = scene.step({{4.0, 0.0}});

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_EQ(out.tracked_objs[0].obj_id, id);
    EXPECT_EQ(out.tracked_objs[0].misses_in_a_row, 1U);
    EXPECT_NEAR(out.tracked_objs[0].x_seq, 0.0, 1e-6);
}

TEST(Tracker, GateEdgeIsWhereTheThresholdSays)
{
    // runs the filter by hand to find how far a settled track's gate reaches (about 1 m), then
    // checks a cluster just inside it is matched and one just outside isn't
    auto s = rt::kf::init({0.0, 0.0}, kDt, kDefaultCfg);
    for (int k = 2; k <= 10; ++k)
    {
        s = rt::kf::predict(s, k * kDt, kDefaultCfg);
        s = rt::kf::update(s, {0.0, 0.0}, kDefaultCfg);
    }
    s = rt::kf::predict(s, 11 * kDt, kDefaultCfg);
    const double var = rt::kf::innovation(s, {0.0, 0.0}, kDefaultCfg).S(0, 0);
    const double reach = std::sqrt(kDefaultCfg.gate_threshold * var);

    Scene inside;
    inside.play("HHHHHHHHHH");
    const auto matched = inside.step({{0.98 * reach, 0.0}});
    ASSERT_EQ(matched.tracked_objs.size(), 1U);
    EXPECT_EQ(matched.tracked_objs[0].misses_in_a_row, 0U);

    Scene outside;
    outside.play("HHHHHHHHHH");
    const auto missed = outside.step({{1.02 * reach, 0.0}});
    ASSERT_EQ(missed.tracked_objs.size(), 1U);
    EXPECT_EQ(missed.tracked_objs[0].misses_in_a_row, 1U);
}

TEST(Tracker, UsesTheConfiguredGate)
{
    // the same 4 m jump, with a gate wide enough to allow it
    rt::TrackerConfig cfg = kDefaultCfg;
    cfg.gate_threshold = 1000.0;

    Scene scene(cfg);
    scene.play("HHHHHHHHHH");
    const auto out = scene.step({{4.0, 0.0}});

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_EQ(out.tracked_objs[0].misses_in_a_row, 0U);
    EXPECT_GT(out.tracked_objs[0].x_seq, 0.5);
}

TEST(Tracker, OneClusterUpdatesOnlyOneTrack)
{
    // two settled tracks 1.2 m apart, then one cluster in both gates, slightly nearer the first
    Scene scene;
    for (int k = 0; k < 10; ++k)
    {
        scene.step({{0.0, 0.0}, {1.2, 0.0}});
    }
    const auto out = scene.step({{0.5, 0.0}});

    ASSERT_EQ(out.tracked_objs.size(), 2U);
    EXPECT_EQ(object_near(out, {0.0, 0.0}).misses_in_a_row, 0U);
    EXPECT_EQ(object_near(out, {1.2, 0.0}).misses_in_a_row, 1U);
}

TEST(Tracker, NewTrackDoesntStealFromASettledOne)
{
    // a settled track at 0, and one born last frame at 1.0. One cluster appears at 0.6, in both
    // gates. The new track is closer, and so uncertain that its d^2 is tiny, but the settled one
    // should win. That needs ln(det S) in the cost: d^2 on its own picks the new track
    Scene scene;
    const auto id = object_near(scene.play("HHHHHHHHHH"), {}).obj_id;
    scene.step({{0.0, 0.0}, {1.0, 0.0}});
    const auto out = scene.step({{0.6, 0.0}});

    ASSERT_EQ(out.tracked_objs.size(), 1U);
    EXPECT_EQ(out.tracked_objs[0].obj_id, id);
    EXPECT_EQ(out.tracked_objs[0].misses_in_a_row, 0U);
}

// ---- several objects ----

TEST(Tracker, KeepsIdsWhateverOrderTheClustersComeIn)
{
    // two objects 5 m apart, driving opposite ways, with the clusters swapped every other frame
    Scene scene;
    std::set<std::int64_t> right_ids;
    std::set<std::int64_t> left_ids;
    for (int k = 0; k < 40; ++k)
    {
        const double t = scene.time() + kDt;
        const Pos right{-15.0 + 10.0 * t, 0.0};
        const Pos left{15.0 - 10.0 * t, 5.0};
        const auto out = k % 2 == 0 ? scene.step({right, left}) : scene.step({left, right});
        if (k >= 3)
        {
            ASSERT_EQ(out.tracked_objs.size(), 2U);
            right_ids.insert(object_near(out, right).obj_id);
            left_ids.insert(object_near(out, left).obj_id);
        }
    }

    EXPECT_EQ(right_ids.size(), 1U);
    EXPECT_EQ(left_ids.size(), 1U);
    EXPECT_NE(*right_ids.begin(), *left_ids.begin());
}

TEST(Tracker, DeletingOneTrackLeavesTheOthersAlone)
{
    // three objects. The first disappears, and an unrelated one appears while the first is being
    // deleted. The other two must keep their ids and stay matched every frame
    const Pos a{0.0, 0.0};
    const Pos b{20.0, 0.0};
    const Pos c{40.0, 0.0};
    const Pos d{60.0, 0.0};

    Scene scene;
    rt::TrackFrame out{};
    for (int k = 0; k < 6; ++k)
    {
        out = scene.step({a, b, c});
    }
    const auto id_b = object_near(out, b).obj_id;
    const auto id_c = object_near(out, c).obj_id;

    for (int k = 0; k < 10; ++k)
    {
        SCOPED_TRACE(k);
        out = scene.step({c, d, b});
        EXPECT_EQ(object_near(out, b).obj_id, id_b);
        EXPECT_EQ(object_near(out, c).obj_id, id_c);
        EXPECT_EQ(object_near(out, b).misses_in_a_row, 0U);
        EXPECT_EQ(object_near(out, c).misses_in_a_row, 0U);
    }
    EXPECT_EQ(out.tracked_objs.size(), 3U); // b, c and d
}

TEST(Tracker, IdsAreNeverReused)
{
    // the same spot, tracked, lost, then tracked again
    Scene scene;
    std::set<std::int64_t> ids;
    for (int k = 0; k < 3; ++k)
    {
        ids.insert(object_near(scene.play("HHHH"), {}).obj_id);
        EXPECT_TRUE(scene.play("MMMMM").tracked_objs.empty());
    }
    EXPECT_EQ(ids.size(), 3U);
}

TEST(Tracker, FollowsSeveralNoisyObjectsWithMisses)
{
    // five objects at different speeds for 200 frames, with 0.2 m of noise and 10% of clusters
    // missing. Each must keep one id from its first report to the end, and be close to the truth
    struct Object
    {
        Pos start;
        double vx{};
        double vy{};
    };
    const std::vector<Object> objects{
        {{0.0, 0.0}, 15.0, 0.0},    {{200.0, 6.0}, -12.0, 0.0}, {{20.0, 15.0}, 1.2, 0.5},
        {{30.0, -15.0}, 0.0, -5.0}, {{0.0, -10.0}, 8.0, 0.0},
    };

    std::mt19937 rng(5);
    std::normal_distribution<double> noise(0.0, 0.2);
    std::bernoulli_distribution seen(0.9);

    Scene scene;
    std::vector<std::set<std::int64_t>> ids(objects.size());
    for (int k = 0; k < 200; ++k)
    {
        const double t = scene.time() + kDt;
        std::vector<Pos> truth;
        std::vector<Pos> clusters;
        for (const Object& o : objects)
        {
            truth.push_back({o.start.x + o.vx * t, o.start.y + o.vy * t});
            if (seen(rng))
            {
                clusters.push_back({truth.back().x + noise(rng), truth.back().y + noise(rng)});
            }
        }
        std::ranges::shuffle(clusters, rng);

        const auto out = scene.step(clusters);
        if (k >= 20)
        {
            SCOPED_TRACE(k);
            for (std::size_t i = 0; i < objects.size(); ++i)
            {
                const auto obj = object_near(out, truth[i]);
                ids[i].insert(obj.obj_id);
                EXPECT_NEAR(obj.vx, objects[i].vx, 3.0);
                EXPECT_NEAR(obj.vy, objects[i].vy, 3.0);
            }
        }
    }

    std::set<std::int64_t> all_ids;
    for (const auto& one : ids)
    {
        EXPECT_EQ(one.size(), 1U);
        all_ids.insert(one.begin(), one.end());
    }
    EXPECT_EQ(all_ids.size(), objects.size());
}
