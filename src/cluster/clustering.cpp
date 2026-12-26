// Clustering: groups each frame's moving detections into objects with DBSCAN, by position only.
// Detections that aren't close enough to any group are left out as noise.

#include "rt/cluster/clustering.hpp"
#include "rt/configs.hpp"
#include "rt/types.hpp"

#include <algorithm>
#include <cstddef>
#include <deque>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

struct ClusterLabels
{
    std::vector<std::size_t> labels;
    std::size_t count{};
};

constexpr std::size_t kNoCluster = std::numeric_limits<std::size_t>::max();

[[nodiscard]]
std::vector<std::vector<std::size_t>>
generate_neighbor_list(const std::vector<rt::SeqDetection>& dets, const double eps_m)
{
    const double eps_sq = eps_m * eps_m;
    std::vector<std::vector<std::size_t>> neighbors(dets.size());

    // iterate through dets, hang onto curr idx
    for (std::size_t i = 0; i < dets.size(); i++)
    {
        const rt::SeqDetection& det1 = dets[i];

        for (std::size_t j = i + 1; j < dets.size(); j++)
        {
            const rt::SeqDetection& det2 = dets[j];

            // check distance between dets
            const double dx = det1.x_seq - det2.x_seq;
            const double dy = det1.y_seq - det2.y_seq;

            if (((dx * dx) + (dy * dy)) <= eps_sq)
            {
                // add j as a neighbor of i and vice-versa
                neighbors[i].push_back(j);
                neighbors[j].push_back(i);
            }
        }
    }

    return neighbors;
}

[[nodiscard]]
std::vector<bool> determine_core_pts(const std::size_t min_pts,
                                     const std::vector<std::vector<std::size_t>>& neighbors)
{
    std::vector<bool> core_pts(neighbors.size());

    // a detection is a core point if its neighbor count + 1 (itself) is at least min_pts
    for (std::size_t i = 0; i < neighbors.size(); i++)
    {
        core_pts[i] = ((neighbors[i].size() + 1) >= min_pts);
    }

    return core_pts;
}

[[nodiscard]]
ClusterLabels grow_clusters(const std::vector<bool>& core_pts,
                            const std::vector<std::vector<std::size_t>>& neighbors)
{
    std::size_t cluster_count{};
    std::vector<std::size_t> labels(neighbors.size(), kNoCluster);

    std::deque<std::size_t> q{};

    // iterate through all detections
    for (std::size_t i = 0; i < neighbors.size(); i++)
    {
        // skip if not a core point or already in a cluster
        if (core_pts[i] && labels[i] == kNoCluster)
        {
            // add det to cluster and queue
            labels[i] = cluster_count;

            q.emplace_back(i);

            // expand cluster
            while (!q.empty())
            {
                const auto n_idx = q.front();
                q.pop_front();

                for (const auto& nei : neighbors[n_idx])
                {
                    if (core_pts[nei] && labels[nei] == kNoCluster)
                    {
                        labels[nei] = cluster_count;
                        q.push_back(nei);
                    }
                }
            }

            cluster_count++;
        }
    }

    return ClusterLabels{.labels = std::move(labels), .count = cluster_count};
}

void handle_edge_pts(const std::vector<rt::SeqDetection>& dets, const std::vector<bool>& core_pts,
                     const std::vector<std::vector<std::size_t>>& neighbors,
                     std::vector<std::size_t>& labels)
{
    for (std::size_t i = 0; i < dets.size(); i++)
    {
        if (!core_pts[i])
        {
            double curr_min = std::numeric_limits<double>::max();
            std::optional<std::size_t> nearest{std::nullopt};

            // iterate through neighbors
            for (const auto& nei : neighbors[i])
            {
                if (core_pts[nei])
                {
                    // find closest one that is also a core point
                    const double dx = dets[i].x_seq - dets[nei].x_seq;
                    const double dy = dets[i].y_seq - dets[nei].y_seq;

                    const double sq_dist = ((dx * dx) + (dy * dy));

                    if (sq_dist < curr_min)
                    {
                        curr_min = sq_dist;
                        nearest = nei;
                    }
                }
            }

            // join cluster
            if (nearest.has_value())
            {
                labels[i] = labels[*nearest];
            }
        }
    }
}

[[nodiscard]]
double find_median(std::span<double> values)
{
    if (values.empty())
    {
        throw std::runtime_error("ERROR: clustering cannot take the median of zero values");
    }

    const std::size_t mid = values.size() / 2;
    const auto mid_it = values.begin() + static_cast<std::ptrdiff_t>(mid);

    // put the value a full sort would place at mid there; everything left of it is <= it
    std::ranges::nth_element(values, mid_it);
    const double upper_mid = *mid_it;

    if (values.size() % 2 != 0)
    {
        return upper_mid;
    }

    // the left part holds the mid smallest values, so its largest is the lower middle
    const double lower_mid = *std::ranges::max_element(values.first(mid));
    return (lower_mid + upper_mid) / 2.0;
}

[[nodiscard]]
std::vector<rt::Cluster> build_outputs(const std::vector<rt::SeqDetection>& dets,
                                       const ClusterLabels& cluster_labels)
{
    std::vector<rt::Cluster> clusters(cluster_labels.count);

    for (std::size_t i = 0; i < cluster_labels.labels.size(); i++)
    {
        if (cluster_labels.labels[i] != kNoCluster)
        {
            clusters[cluster_labels.labels[i]].members.push_back(i);
        }
    }

    // one scratch buffer for every cluster's velocities: it grows to the largest cluster once
    std::vector<double> vr_comp_array{};

    for (auto& cluster : clusters)
    {
        double sum_t_s{0.0};
        double sum_seq_x{0.0};
        double sum_seq_y{0.0};

        for (const auto& mem : cluster.members)
        {
            sum_t_s += dets[mem].t_s;
            sum_seq_x += dets[mem].x_seq;
            sum_seq_y += dets[mem].y_seq;
            vr_comp_array.push_back(dets[mem].vr_comp);
        }

        const std::size_t cluster_size = cluster.members.size();
        cluster.t_s = sum_t_s / static_cast<double>(cluster_size);
        cluster.seq_x = sum_seq_x / static_cast<double>(cluster_size);
        cluster.seq_y = sum_seq_y / static_cast<double>(cluster_size);

        cluster.vr_comp = find_median(vr_comp_array);

        vr_comp_array.clear();
    }

    return clusters;
}

} // namespace

namespace rt
{

[[nodiscard]]
ClusterFrame cluster_detections(SeqFrame seq_frame, const ClusterConfig& cfg)
{
    if (seq_frame.detections.empty())
    {
        return ClusterFrame{
            .frame_idx = seq_frame.frame_idx,
            .frame_time = seq_frame.frame_time,
            .ego_state = seq_frame.ego_state,
            .detections = {},
            .clusters = {},
        };
    }

    const std::vector<std::vector<std::size_t>> neighbors =
        generate_neighbor_list(seq_frame.detections, cfg.eps_m);

    const std::vector<bool> core_pts = determine_core_pts(cfg.min_pts, neighbors);

    ClusterLabels cluster_labels = grow_clusters(core_pts, neighbors);

    handle_edge_pts(seq_frame.detections, core_pts, neighbors, cluster_labels.labels);

    std::vector<Cluster> clusters = build_outputs(seq_frame.detections, cluster_labels);

    return ClusterFrame{
        .frame_idx = seq_frame.frame_idx,
        .frame_time = seq_frame.frame_time,
        .ego_state = seq_frame.ego_state,
        .detections = std::move(seq_frame.detections),
        .clusters = std::move(clusters),
    };
}

} // namespace rt
