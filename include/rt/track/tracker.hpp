#pragma once

#include "rt/configs.hpp"
#include "rt/track/kalman_filter.hpp"
#include "rt/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rt
{

struct Track
{
    std::int64_t obj_id{};         // unique id, never reused
    kf::State state{};             // position and velocity estimate, sequence frame
    bool confirmed{};              // has had enough hits to be reported
    std::size_t hits{};            // frames matched to a cluster, counting the first
    std::size_t age{};             // frames since it was created, counting the first
    std::size_t misses_in_a_row{}; // frames since its last hit
};

class Tracker
{
  public:
    explicit Tracker(const TrackerConfig& cfg) : cfg_(cfg)
    {
    }

    [[nodiscard]]
    TrackFrame process(const ClusterFrame& frame);

  private:
    TrackerConfig cfg_;
    std::vector<Track> tracks_;
    std::int64_t nxt_id_{};
};

} // namespace rt
