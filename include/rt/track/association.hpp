#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace rt::assoc
{

// one track paired with one cluster
struct Match
{
    std::size_t row{}; // the track's row in the cost matrix
    std::size_t col{}; // the cluster's column in the cost matrix
};

struct Assignment
{
    std::vector<Match> matches;              // sorted by row
    std::vector<std::size_t> unmatched_rows; // tracks with no cluster, ascending
    std::vector<std::size_t> unmatched_cols; // clusters with no track, ascending
};

// Pairs rows (tracks) with columns (clusters), each used at most once. An infinite cost means the
// pair isn't allowed. Makes as many allowed matches as possible, then the lowest total among
// those. Throws on NaN or negative infinity
[[nodiscard]]
Assignment solve(const Eigen::MatrixXd& cost);

} // namespace rt::assoc
