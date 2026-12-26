// Metrics: scores the tracker by pairing its tracks with the real objects in every frame.
// The rules are under "Scoring" in docs/conventions.md.

#include "rt/eval/metrics.hpp"
#include "rt/eval/truth.hpp"
#include "rt/track/association.hpp"
#include "rt/types.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{

constexpr double kMaxMatchDistance = 2; // meters

// NaN if there is nothing to divide by, since 0 would look like a real score
double ratio(double top, double bottom)
{
    if (bottom == 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return top / bottom;
}

// distance from each track (row) to each object (col), infinity if they can't be paired
Eigen::MatrixXd build_cost(const rt::TrackFrame& trk_frame, const rt::eval::TruthFrame& truth_frame,
                           const std::map<std::int64_t, std::int64_t>& last_pairs)
{
    Eigen::MatrixXd cost{
        Eigen::MatrixXd::Constant(std::ssize(trk_frame.tracked_objs), std::ssize(truth_frame.objs),
                                  std::numeric_limits<double>::infinity()),
    };

    for (Eigen::Index col = 0; col < cost.cols(); col++)
    {
        for (Eigen::Index row = 0; row < cost.rows(); row++)
        {
            const auto& track = trk_frame.tracked_objs[row];
            const auto& obj = truth_frame.objs[col];

            const double dist = std::hypot((track.x_seq - obj.x_seq), (track.y_seq - obj.y_seq));

            if (dist <= kMaxMatchDistance)
            {
                cost(row, col) = dist;
            }
        }
    }

    // a pair from last frame stays together, cross out every other choice for both
    for (Eigen::Index col = 0; col < cost.cols(); col++)
    {
        for (Eigen::Index row = 0; row < cost.rows(); row++)
        {
            const auto& track = trk_frame.tracked_objs[row];
            const auto& obj = truth_frame.objs[col];

            const double dist = cost(row, col);

            if (dist <= kMaxMatchDistance && last_pairs.contains(obj.obj_id) &&
                last_pairs.at(obj.obj_id) == track.obj_id)
            {
                cost.row(row).setConstant(std::numeric_limits<double>::infinity());
                cost.col(col).setConstant(std::numeric_limits<double>::infinity());
                cost(row, col) = dist;
            }
        }
    }

    return cost;
}

} // namespace

namespace rt::eval
{

Scores& operator+=(Scores& total, const Scores& s)
{
    total.frames += s.frames;
    total.positions += s.positions;
    total.found += s.found;
    total.missed += s.missed;
    total.false_live += s.false_live;
    total.false_coasting += s.false_coasting;
    total.id_switches += s.id_switches;
    total.sum_error += s.sum_error;
    total.objects_found += s.objects_found;
    total.frames_to_find += s.frames_to_find;

    return total;
}

// how much of what was there did we find?
double recall(const Scores& s)
{
    return ratio(static_cast<double>(s.found), static_cast<double>(s.positions));
}

// how many tracks on nothing in a typical frame?
double false_per_frame(const Scores& s)
{
    const auto all_false = static_cast<double>(s.false_live + s.false_coasting);
    return ratio(all_false, static_cast<double>(s.frames));
}

// when we find something, how far off are we?
double mean_error(const Scores& s)
{
    return ratio(s.sum_error, static_cast<double>(s.found));
}

// how long until we first find an object?
double mean_frames_to_find(const Scores& s)
{
    return ratio(static_cast<double>(s.frames_to_find), static_cast<double>(s.objects_found));
}

// one overall score: 1 minus the mistakes per real position
double mota(const Scores& s)
{
    const auto mistakes =
        static_cast<double>(s.missed + s.false_live + s.false_coasting + s.id_switches);
    return 1 - ratio(mistakes, static_cast<double>(s.positions));
}

Scores score(const std::vector<TrackFrame>& tracks, const std::vector<TruthFrame>& truth)
{
    Scores res{};

    // all three are by object id
    std::map<std::int64_t, std::int64_t> last_track{}; // last track to find it, however long ago
    std::map<std::int64_t, std::int64_t> first_seen{}; // frame it first appeared in
    std::map<std::int64_t, std::int64_t> last_pairs{}; // its track in the previous frame only

    for (const auto& trk_frame : tracks)
    {
        if (trk_frame.frame_idx >= std::ssize(truth))
        {
            throw std::runtime_error("ERROR: metrics encountered out of sync track / truth");
        }

        // look up by frame_idx, since the tracker can skip frames
        const auto& truth_frame = truth[trk_frame.frame_idx];

        for (const auto& obj : truth_frame.objs)
        {
            first_seen.try_emplace(obj.obj_id, trk_frame.frame_idx);
        }

        res.frames += 1;
        res.positions += truth_frame.objs.size();

        const Eigen::MatrixXd cost{build_cost(trk_frame, truth_frame, last_pairs)};

        last_pairs.clear();

        const assoc::Assignment assignment = assoc::solve(cost);

        for (const auto& match : assignment.matches)
        {
            res.found += 1;
            res.sum_error +=
                cost(static_cast<Eigen::Index>(match.row), static_cast<Eigen::Index>(match.col));

            const auto obj_id = truth_frame.objs[match.col].obj_id;
            const auto track_id = trk_frame.tracked_objs[match.row].obj_id;

            // found for the first time
            if (!last_track.contains(obj_id))
            {
                res.objects_found += 1;
                res.frames_to_find += (trk_frame.frame_idx - first_seen[obj_id]);
            }
            else if (last_track[obj_id] != track_id)
            {
                res.id_switches += 1;
            }

            last_track[obj_id] = track_id;
            last_pairs[obj_id] = track_id;
        }

        res.missed += assignment.unmatched_cols.size();

        for (const auto& unmatched_row : assignment.unmatched_rows)
        {
            if (trk_frame.tracked_objs[unmatched_row].misses_in_a_row > 0)
            {
                res.false_coasting += 1;
            }
            else
            {
                res.false_live += 1;
            }
        }
    }

    return res;
}

} // namespace rt::eval
