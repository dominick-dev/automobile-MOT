#include "rt/cluster/clustering.hpp"
#include "rt/configs.hpp"
#include "rt/types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace
{

// the values chosen in docs/conventions.md, "Clustering"
constexpr rt::ClusterConfig kDefaultCfg{.eps_m = 2.5, .min_pts = 2};

// a moving detection at (x, y); everything not under test is left at a fixed value
rt::SeqDetection det(double x, double y, double vr_comp = 5.0, double t_s = 0.0)
{
    return rt::SeqDetection{
        .t_s = t_s,
        .sensor_id = 1,
        .x_seq = x,
        .y_seq = y,
        .range = 20.0,
        .bearing_seq = 0.0,
        .rcs = 0.0,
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

using Members = std::vector<std::size_t>;

// Each cluster as the set of its detections' positions. Indices change when the input is
// shuffled, positions don't, so this is what two runs on shuffled input are compared by.
std::set<std::set<std::pair<double, double>>> groups_by_position(const rt::ClusterFrame& out)
{
    std::set<std::set<std::pair<double, double>>> groups;
    for (const auto& cluster : out.clusters)
    {
        std::set<std::pair<double, double>> group;
        for (const auto m : cluster.members)
        {
            group.emplace(out.detections[m].x_seq, out.detections[m].y_seq);
        }
        groups.insert(group);
    }
    return groups;
}

} // namespace

// ---------------------------------------------------------------------------
// Frame handling
// ---------------------------------------------------------------------------

TEST(Clustering, EmptyFrameGivesNoClusters)
{
    // empty frames still flow on to the tracker so tracks can coast, so the frame's
    // index, time and ego pose must come through
    const auto out = rt::cluster_detections(frame({}), kDefaultCfg);
    EXPECT_TRUE(out.clusters.empty());
    EXPECT_TRUE(out.detections.empty());
    EXPECT_EQ(out.frame_idx, 42);
    EXPECT_DOUBLE_EQ(out.frame_time, 3.15);
    EXPECT_DOUBLE_EQ(out.ego_state.x_seq, 100.0);
}

// gtest's EXPECT macros each expand to a branch, which is all the complexity check counts here
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST(Clustering, PassesFrameFieldsAndDetectionsThrough)
{
    // detections come out unchanged and in the same order, noise included, since members
    // index into them
    const std::vector<rt::SeqDetection> in = {det(0.0, 0.0), det(50.0, 0.0), det(1.0, 0.0)};
    const auto out = rt::cluster_detections(frame(in), kDefaultCfg);

    EXPECT_EQ(out.frame_idx, 42);
    EXPECT_DOUBLE_EQ(out.frame_time, 3.15);
    EXPECT_DOUBLE_EQ(out.ego_state.x_seq, 100.0);
    ASSERT_EQ(out.detections.size(), in.size());
    for (std::size_t i = 0; i < in.size(); ++i)
    {
        EXPECT_DOUBLE_EQ(out.detections[i].x_seq, in[i].x_seq);
        EXPECT_DOUBLE_EQ(out.detections[i].y_seq, in[i].y_seq);
    }
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

TEST(Clustering, LoneDetectionIsNoise)
{
    const auto out = rt::cluster_detections(frame({det(0.0, 0.0)}), kDefaultCfg);
    EXPECT_TRUE(out.clusters.empty());
}

TEST(Clustering, PairWithinEpsFormsOneCluster)
{
    const auto out = rt::cluster_detections(frame({det(0.0, 0.0), det(1.0, 0.0)}), kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1}));
}

TEST(Clustering, TwoSeparateGroupsInterleaved)
{
    // groups at x≈0 and x≈100, listed alternately so membership can't come from input order.
    // Clusters are numbered by their lowest-index detection, and members are ascending.
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0), det(100.0, 0.0), det(1.0, 0.0), det(101.0, 0.0)}), kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 2U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 2}));
    EXPECT_EQ(out.clusters[1].members, (Members{1, 3}));
}

TEST(Clustering, NoiseIsLeftOutOfClusters)
{
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0), det(1.0, 0.0), det(30.0, 30.0), det(2.0, 0.0)}), kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 3}));
}

TEST(Clustering, ChainFormsOneCluster)
{
    // neighbors of neighbors join: the ends are 8 m apart, far beyond eps
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0), det(2.0, 0.0), det(4.0, 0.0), det(6.0, 0.0), det(8.0, 0.0)}),
        kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2, 3, 4}));
}

TEST(Clustering, NeighborBoundaryIsInclusive)
{
    // 2.5 is exact in floating point, so exactly eps apart is a real test of "at most eps"
    const auto at_eps = rt::cluster_detections(frame({det(0.0, 0.0), det(2.5, 0.0)}), kDefaultCfg);
    ASSERT_EQ(at_eps.clusters.size(), 1U);
    EXPECT_EQ(at_eps.clusters[0].members, (Members{0, 1}));

    const auto past_eps =
        rt::cluster_detections(frame({det(0.0, 0.0), det(2.75, 0.0)}), kDefaultCfg);
    EXPECT_TRUE(past_eps.clusters.empty());
}

TEST(Clustering, MinPtsOneMakesEveryDetectionACluster)
{
    // min_pts counts the detection itself, so with 1 nothing is noise
    const rt::ClusterConfig cfg{.eps_m = 2.5, .min_pts = 1};
    const auto out = rt::cluster_detections(frame({det(0.0, 0.0), det(50.0, 0.0)}), cfg);
    ASSERT_EQ(out.clusters.size(), 2U);
    EXPECT_EQ(out.clusters[0].members, (Members{0}));
    EXPECT_EQ(out.clusters[1].members, (Members{1}));
}

TEST(Clustering, CoreCountIncludesItself)
{
    // with min_pts 2, one neighbor is enough: a pair is a cluster, not noise
    // with min_pts 3, a pair is noise: each has only itself plus one
    const rt::ClusterConfig three{.eps_m = 2.5, .min_pts = 3};
    const auto out = rt::cluster_detections(frame({det(0.0, 0.0), det(1.0, 0.0)}), three);
    EXPECT_TRUE(out.clusters.empty());
}

// ---------------------------------------------------------------------------
// Edge points (need min_pts >= 3; at min_pts 2 every detection with a neighbor is core)
// ---------------------------------------------------------------------------

TEST(Clustering, EdgePointJoinsWithoutExtendingCluster)
{
    // A B C are core (each has 2+ neighbors), D only has C so it's an edge point and joins,
    // E is out of reach and is noise. The example from the design discussion.
    const rt::ClusterConfig three{.eps_m = 2.5, .min_pts = 3};
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0), det(1.0, 0.0), det(2.0, 0.0), det(4.0, 0.0), det(10.0, 0.0)}), three);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2, 3}));
}

TEST(Clustering, EdgePointDoesNotChain)
{
    // 0-3 are a dense core group. D (x=3.8) has two neighbors, the core at x=1.5 and F, so 3
    // counting itself: below min_pts 4, an edge point. F (x=5.8) only has D. Clusters only
    // spread through core points, so F must not join through D: it's noise.
    const rt::ClusterConfig four{.eps_m = 2.5, .min_pts = 4};
    const auto out = rt::cluster_detections(frame({
                                                det(0.0, 0.0),
                                                det(0.5, 0.0),
                                                det(1.0, 0.0),
                                                det(1.5, 0.0),
                                                det(3.8, 0.0),
                                                det(5.8, 0.0),
                                            }),
                                            four);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2, 3, 4}));
}

TEST(Clustering, EdgePointJoinsNearestCore)
{
    // Two 4-point clusters, every point core at min_pts 4. The edge point E at the origin has
    // one neighbor in each: left core at x=-2 (2.0 m away), right core at x=1.5 (1.5 m away).
    // E has 2 neighbors, so 3 counting itself: not core. It joins the nearer, right cluster.
    const rt::ClusterConfig four{.eps_m = 2.5, .min_pts = 4};
    const auto out = rt::cluster_detections(frame({
                                                // left cluster, 0-3
                                                det(-2.0, 0.0),
                                                det(-4.0, 0.0),
                                                det(-3.5, 1.0),
                                                det(-3.5, -1.0),
                                                // right cluster, 4-7
                                                det(1.5, 0.0),
                                                det(3.5, 0.0),
                                                det(3.0, 1.0),
                                                det(3.0, -1.0),
                                                // edge point, 8
                                                det(0.0, 0.0),
                                            }),
                                            four);
    ASSERT_EQ(out.clusters.size(), 2U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2, 3}));
    EXPECT_EQ(out.clusters[1].members, (Members{4, 5, 6, 7, 8}));
}

TEST(Clustering, EdgePointTieGoesToLowerIndexCore)
{
    // Same shape, mirrored so E is exactly 2.0 m from both cores. The right cluster is listed
    // first, so it's created first (cluster 0), but the left core has the lower index (6 vs 7).
    // The rule compares the tied core points, not cluster order: E joins the left cluster.
    const rt::ClusterConfig four{.eps_m = 2.5, .min_pts = 4};
    const auto out = rt::cluster_detections(frame({
                                                // right cluster's other points, 0-2
                                                det(4.0, 0.0),
                                                det(3.5, 1.0),
                                                det(3.5, -1.0),
                                                // left cluster's other points, 3-5
                                                det(-4.0, 0.0),
                                                det(-3.5, 1.0),
                                                det(-3.5, -1.0),
                                                // left core 6, right core 7
                                                det(-2.0, 0.0),
                                                det(2.0, 0.0),
                                                // edge point, 8
                                                det(0.0, 0.0),
                                            }),
                                            four);
    ASSERT_EQ(out.clusters.size(), 2U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2, 7}));
    EXPECT_EQ(out.clusters[1].members, (Members{3, 4, 5, 6, 8}));
}

// ---------------------------------------------------------------------------
// Cluster outputs
// ---------------------------------------------------------------------------

TEST(Clustering, PositionAndTimeAreMeans)
{
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0, 5.0, 0.01), det(1.0, 2.0, 5.0, 0.02), det(2.0, 1.0, 5.0, 0.06)}),
        kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_DOUBLE_EQ(out.clusters[0].seq_x, 1.0);
    EXPECT_DOUBLE_EQ(out.clusters[0].seq_y, 1.0);
    EXPECT_DOUBLE_EQ(out.clusters[0].t_s, 0.03);
}

TEST(Clustering, VelocityIsMedianOddCount)
{
    // the 100 m/s outlier would drag a mean to ~34; the median ignores it
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0, 1.0), det(1.0, 0.0, 100.0), det(2.0, 0.0, 2.0)}), kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_DOUBLE_EQ(out.clusters[0].vr_comp, 2.0);
}

TEST(Clustering, VelocityIsMedianEvenCount)
{
    // even count: the mean of the two middle values, (2 + 3) / 2
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0, 3.0), det(1.0, 0.0, 10.0), det(2.0, 0.0, 1.0), det(3.0, 0.0, 2.0)}),
        kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_DOUBLE_EQ(out.clusters[0].vr_comp, 2.5);
}

TEST(Clustering, MedianDoesNotReorderMembers)
{
    // velocities in descending order: sorting them must not reorder the member list
    const auto out = rt::cluster_detections(
        frame({det(0.0, 0.0, 9.0), det(1.0, 0.0, 5.0), det(2.0, 0.0, 1.0)}), kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 1U);
    EXPECT_EQ(out.clusters[0].members, (Members{0, 1, 2}));
}

TEST(Clustering, EachClusterGetsItsOwnMedian)
{
    // the velocity buffer is reused across clusters: if it isn't emptied between them, the
    // second cluster's median would be taken over {1, 2, 3, 10, 20} and come out as 3, not 15
    const auto out = rt::cluster_detections(frame({
                                                det(0.0, 0.0, 1.0),
                                                det(1.0, 0.0, 2.0),
                                                det(2.0, 0.0, 3.0),
                                                det(100.0, 0.0, 10.0),
                                                det(101.0, 0.0, 20.0),
                                            }),
                                            kDefaultCfg);
    ASSERT_EQ(out.clusters.size(), 2U);
    EXPECT_DOUBLE_EQ(out.clusters[0].vr_comp, 2.0);
    EXPECT_DOUBLE_EQ(out.clusters[1].vr_comp, 15.0);
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

TEST(Clustering, ShuffledInputGivesSameGroups)
{
    // two groups, a chain, and noise; any input order must give the same groupings
    const std::vector<rt::SeqDetection> dets = {
        det(0.0, 0.0),   det(1.0, 0.5),   det(0.5, 1.5),  // group near origin
        det(20.0, 0.0),  det(22.0, 0.0),  det(24.0, 0.0), // chain
        det(50.0, 50.0), det(-30.0, 5.0),                 // noise
        det(10.0, 10.0), det(11.0, 10.0),                 // pair
    };
    const auto reference = groups_by_position(rt::cluster_detections(frame(dets), kDefaultCfg));
    ASSERT_EQ(reference.size(), 3U);

    // fixed seed on purpose: the same shuffles on every run, so a failure reproduces
    std::mt19937 rng(7); // NOLINT(bugprone-random-generator-seed)
    for (int trial = 0; trial < 20; ++trial)
    {
        auto shuffled = dets;
        std::ranges::shuffle(shuffled, rng);
        const auto out = rt::cluster_detections(frame(shuffled), kDefaultCfg);
        EXPECT_EQ(groups_by_position(out), reference) << "trial " << trial;
    }
}
