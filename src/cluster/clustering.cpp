#include "rt/cluster/clustering.hpp"
#include "rt/configs.hpp"
#include "rt/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <optional>
#include <vector>

namespace rt
{

constexpr std::size_t kNoCluster = std::numeric_limits<std::size_t>::max();

ClusterFrame cluster_detections(SeqFrame seq_frame, const ClusterConfig& cfg)
{
    // det check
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

    // generate a neighbor list
    std::vector<std::vector<std::size_t>> neighbors(seq_frame.detections.size());

    // iterate through dets, hang onto curr idx
    for (std::size_t i = 0; i < seq_frame.detections.size() - 1; i++)
    {
        const SeqDetection& det1 = seq_frame.detections[i];

        for (std::size_t j = i + 1; j < seq_frame.detections.size(); j++)
        {
            const SeqDetection& det2 = seq_frame.detections[j];

            // check distance between dets
            if (std::hypot(det1.x_seq - det2.x_seq, det1.y_seq - det2.y_seq) <= cfg.eps_m)
            {
                // add j as a neighbor of i and vice-versa
                neighbors[i].push_back(j);
                neighbors[j].push_back(i);
            }
        }
    }

    // determine core points
    // a detection is a core if its neighbor count + 1 (itself) is at  least min_pts
    std::vector<bool> core_pts(seq_frame.detections.size());
    for (std::size_t i = 0; i < seq_frame.detections.size(); i++)
    {
        if ((neighbors[i].size() + 1) >= cfg.min_pts)
        {
            core_pts[i] = true;
        }
    }

    // grow clusters
    std::vector<Cluster> clusters{};
    std::vector<std::size_t> labels(seq_frame.detections.size(), kNoCluster);
    std::size_t nxt_cluster = 0;

    // iterate through all detections
    for (std::size_t i = 0; i < seq_frame.detections.size(); i++)
    {
        // skip if not a core point or already in a cluster
        if (core_pts[i] && labels[i] == kNoCluster)
        {
            // add det to cluster and queue
            labels[i] = nxt_cluster;

            std::deque<std::size_t> q{};
            q.emplace_back(i);

            // expand cluster
            while (!q.empty())
            {
                auto n_idx = q.front();
                q.pop_front();

                for (const auto& nei : neighbors[n_idx])
                {
                    if (core_pts[nei] && labels[nei] == kNoCluster)
                    {
                        labels[nei] = nxt_cluster;
                        q.push_back(nei);
                    }
                }
            }

            nxt_cluster++;
        }
    }

    // handle edge points
    for (std::size_t i = 0; i < seq_frame.detections.size(); i++)
    {
        if (!core_pts[i])
        {
            double curr_min = std::numeric_limits<double>::max();
            std::optional<std::size_t> nearest{std::nullopt};

            // iterate through neighbors
            for (const auto& nei : neighbors[i])
            {
                // find closest one that is also a core point
                auto dist =
                    std::hypot(seq_frame.detections[i].x_seq - seq_frame.detections[nei].x_seq,
                               seq_frame.detections[i].y_seq - seq_frame.detections[nei].y_seq);

                if (core_pts[nei] && dist < curr_min)
                {
                    curr_min = dist;

                    nearest = nei;
                }
            }

            // join cluster
            if (nearest.has_value())
            {
                labels[i] = labels[nearest.value()];
            }
        }
    }

    // build outputs
    clusters.resize(nxt_cluster);
    for (std::size_t i = 0; i < labels.size(); i++)
    {
        if (labels[i] != kNoCluster)
        {
            clusters[labels[i]].members.push_back(i);
        }
    }

    for (auto& cluster : clusters)
    {
        double sum_t_s{0.0};
        double sum_seq_x{0.0};
        double sum_seq_y{0.0};
        std::vector<double> vr_comp_array{};

        for (const auto& mem : cluster.members)
        {
            sum_t_s += seq_frame.detections[mem].t_s;
            sum_seq_x += seq_frame.detections[mem].x_seq;
            sum_seq_y += seq_frame.detections[mem].y_seq;
            vr_comp_array.push_back(seq_frame.detections[mem].vr_comp);
        }

        cluster.t_s = sum_t_s / static_cast<double>(cluster.members.size());
        cluster.seq_x = sum_seq_x / static_cast<double>(cluster.members.size());
        cluster.seq_y = sum_seq_y / static_cast<double>(cluster.members.size());

        std::ranges::sort(vr_comp_array);

        const size_t mid = vr_comp_array.size() / 2;

        auto upper_mid = vr_comp_array[mid];

        if (vr_comp_array.size() % 2 != 0)
        {
            cluster.vr_comp = upper_mid;
        }
        else
        {
            auto lower_mid = vr_comp_array[mid - 1];
            cluster.vr_comp = (upper_mid + lower_mid) / 2;
        }
    }

    return ClusterFrame{
        .frame_idx = seq_frame.frame_idx,
        .frame_time = seq_frame.frame_time,
        .ego_state = seq_frame.ego_state,
        .detections = std::move(seq_frame.detections),
        .clusters = std::move(clusters),
    };
}

} // namespace rt
