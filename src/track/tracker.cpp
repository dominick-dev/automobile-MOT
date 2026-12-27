// Tracker: follows clusters from frame to frame, giving each object an id that stays the same
// New tracks are only reported once confirmed, and are deleted after too many misses

#include "rt/track/tracker.hpp"
#include "rt/configs.hpp"
#include "rt/track/association.hpp"
#include "rt/track/kalman_filter.hpp"
#include "rt/types.hpp"

#include <Eigen/Core>
#include <cmath>
#include <limits>

namespace
{

Eigen::Vector2d line_of_sight(const rt::EgoState& ego, const rt::Cluster& cluster)
{
    const Eigen::Vector2d cluster_pos{Eigen::Vector2d(cluster.seq_x, cluster.seq_y)};
    const Eigen::Vector2d car_pos{Eigen::Vector2d(ego.x_seq, ego.y_seq)};

    return (cluster_pos - car_pos).normalized();
}

Eigen::MatrixXd build_cost(const std::vector<rt::Track>& tracks,
                           const std::vector<rt::Cluster>& clusters, const rt::TrackerConfig& cfg)
{
    Eigen::MatrixXd cost{Eigen::MatrixXd::Constant(std::ssize(tracks), std::ssize(clusters),
                                                   std::numeric_limits<double>::infinity())};

    for (Eigen::Index col = 0; col < cost.cols(); col++)
    {
        const auto z{Eigen::Vector2d(clusters[col].seq_x, clusters[col].seq_y)};
        for (Eigen::Index row = 0; row < cost.rows(); row++)
        {
            const auto innov{rt::kf::innovation(tracks[row].state, z, cfg)};
            const double gate_dist{rt::kf::gate_distance(innov)};

            // too far apart stays inf, log term stops uncertain tracks from stealing clusters
            if (gate_dist < cfg.gate_threshold)
            {
                cost(row, col) = gate_dist + std::log(innov.S.determinant());
            }
        }
    }

    return cost;
}

} // namespace

namespace rt
{

TrackFrame Tracker::process(const ClusterFrame& frame)
{
    // predict existing tracks
    for (auto& trk : tracks_)
    {
        trk.state = kf::predict(trk.state, frame.frame_time, cfg_);
        trk.age += 1;
    }

    // build the cost matrix
    const Eigen::MatrixXd cost{build_cost(tracks_, frame.clusters, cfg_)};

    // match new clusters to existing tracks
    const auto assignments{assoc::solve(cost)};
    for (const auto& match : assignments.matches)
    {
        auto& trk = tracks_[match.row];

        const auto& cluster{frame.clusters[match.col]};

        trk.state = kf::update(trk.state, Eigen::Vector2d(cluster.seq_x, cluster.seq_y), cfg_);
        trk.state =
            kf::update_doppler(trk.state, cluster.vr_comp,
                               line_of_sight(frame.ego_state, frame.clusters[match.col]), cfg_);
        trk.hits += 1;
        trk.misses_in_a_row = 0;
    }

    // increment miss count on unmatched tracks
    for (const auto unmatched_row : assignments.unmatched_rows)
    {
        auto& trk{tracks_[unmatched_row]};
        trk.misses_in_a_row += 1;
    }

    // add new clusters (potential tracks) to tracks_
    for (const auto unmatched_col : assignments.unmatched_cols)
    {
        const auto& cluster{frame.clusters[unmatched_col]};

        kf::State state =
            kf::init(Eigen::Vector2d(cluster.seq_x, cluster.seq_y), frame.frame_time, cfg_);

        state = kf::update_doppler(state, cluster.vr_comp, line_of_sight(frame.ego_state, cluster),
                                   cfg_);

        tracks_.push_back(Track{
            .obj_id = nxt_id_++,
            .state = state,
            .hits = 1,
            .age = 1,
        });
    }

    // confirm tracks with enough hits
    for (auto& trk : tracks_)
    {
        if (trk.hits >= cfg_.confirm_hits)
        {
            trk.confirmed = true;
        }
    }

    // delete confirmed, stale tracks as well as unconfirmed tracks that can no longer be confirmed
    std::erase_if(tracks_,
                  [this](const Track& trk)
                  {
                      // confirmed track went stale
                      if (trk.confirmed && trk.misses_in_a_row >= cfg_.misses_before_delete)
                      {
                          return true;
                      }
                      // unconfirmed track never confirmed
                      if (!trk.confirmed &&
                          (trk.age - trk.hits) > (cfg_.confirm_window - cfg_.confirm_hits))
                      {
                          return true;
                      }
                      return false;
                  });

    // build up track frame
    TrackFrame trk_frame{
        .frame_idx = frame.frame_idx,
        .frame_time = frame.frame_time,
        .ego_state = frame.ego_state,
        .tracked_objs = {},
    };

    trk_frame.tracked_objs.reserve(tracks_.size());

    // add confirmed tracks
    for (const auto& trk : tracks_)
    {
        if (trk.confirmed)
        {
            trk_frame.tracked_objs.push_back(TrackedObject{
                .obj_id = trk.obj_id,
                .x_seq = trk.state.x[0],
                .y_seq = trk.state.x[1],
                .vx = trk.state.x[2],
                .vy = trk.state.x[3],
                .misses_in_a_row = trk.misses_in_a_row,
            });
        }
    }

    return trk_frame;
}

} // namespace rt
