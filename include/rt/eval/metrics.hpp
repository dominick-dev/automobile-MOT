#pragma once

#include "rt/eval/truth.hpp"
#include "rt/types.hpp"

#include <cstdint>
#include <vector>

namespace rt::eval
{

// Counts rather than percentages, so scores from several sequences can be added up
struct Scores
{
    std::uint64_t frames{};         // frames scored
    std::uint64_t positions{};      // real object positions, over all frames
    std::uint64_t found{};          // positions with a track
    std::uint64_t missed{};         // positions without a track
    std::uint64_t false_live{};     // tracks on nothing, updated this frame
    std::uint64_t false_coasting{}; // tracks on nothing, coasting
    std::uint64_t id_switches{};    // times an object's track changed
    double sum_error{};             // distance from track to object over all found, meters
    std::uint64_t objects_found{};  // different objects found at least once
    std::uint64_t frames_to_find{}; // frames from first appearing to first found, added up
};

// adds every count, to combine sequences
Scores& operator+=(Scores& total, const Scores& s);

// These are NaN when there is nothing to divide by
[[nodiscard]] double recall(const Scores& s);
[[nodiscard]] double false_per_frame(const Scores& s); // live and coasting
[[nodiscard]] double mean_error(const Scores& s);      // meters
[[nodiscard]] double mean_frames_to_find(const Scores& s);
[[nodiscard]] double mota(const Scores& s); // 1 is perfect, can be negative

// compares the tracker's output for one sequence with where the objects really were. truth[k] must
// be frame k, and it throws if the tracker has a frame that isn't in truth
[[nodiscard]]
Scores score(const std::vector<TrackFrame>& tracks, const std::vector<TruthFrame>& truth);

} // namespace rt::eval
