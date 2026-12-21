// Tests for one-to-one association: the Hungarian algorithm on a track x cluster cost matrix
// (docs/conventions.md, "Tracking").
//
// API under test, in rt::assoc (include/rt/track/association.hpp):
//   struct Match      { std::size_t row; std::size_t col; };
//   struct Assignment {
//       std::vector<Match>       matches;         sorted by row
//       std::vector<std::size_t> unmatched_rows;  ascending
//       std::vector<std::size_t> unmatched_cols;  ascending
//   };
//   Assignment solve(const Eigen::MatrixXd& cost)
//
// Rows are tracks, columns are clusters. An infinite cost means the pair is not allowed (outside
// the gate). The solver makes as many allowed matches as it can, then has the lowest total cost
// among those. Throws on NaN or negative infinity.

#include "rt/track/association.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{

constexpr double kInf = std::numeric_limits<double>::infinity();

using Pairs = std::vector<std::pair<std::size_t, std::size_t>>;
using Indices = std::vector<std::size_t>;

// the matches as (row, col) pairs, so tests can compare them in one line
Pairs pairs(const rt::assoc::Assignment& a)
{
    Pairs out;
    for (const rt::assoc::Match& m : a.matches)
    {
        out.emplace_back(m.row, m.col);
    }
    return out;
}

double total_cost(const Eigen::MatrixXd& cost, const rt::assoc::Assignment& a)
{
    double total = 0.0;
    for (const rt::assoc::Match& m : a.matches)
    {
        total += cost(static_cast<Eigen::Index>(m.row), static_cast<Eigen::Index>(m.col));
    }
    return total;
}

// checks the rules every result must follow, whatever the costs:
//   - matches are sorted by row, unmatched indices ascending
//   - every row is in exactly one of matches and unmatched_rows, and the same for columns
//   - no match uses a pair that isn't allowed
void expect_valid(const Eigen::MatrixXd& cost, const rt::assoc::Assignment& a)
{
    const auto rows = static_cast<std::size_t>(cost.rows());
    const auto cols = static_cast<std::size_t>(cost.cols());

    EXPECT_TRUE(std::ranges::is_sorted(a.matches, {}, &rt::assoc::Match::row));
    EXPECT_TRUE(std::ranges::is_sorted(a.unmatched_rows));
    EXPECT_TRUE(std::ranges::is_sorted(a.unmatched_cols));

    std::vector<int> row_seen(rows, 0);
    std::vector<int> col_seen(cols, 0);
    for (const rt::assoc::Match& m : a.matches)
    {
        ASSERT_LT(m.row, rows);
        ASSERT_LT(m.col, cols);
        ++row_seen[m.row];
        ++col_seen[m.col];
        EXPECT_TRUE(
            std::isfinite(cost(static_cast<Eigen::Index>(m.row), static_cast<Eigen::Index>(m.col))))
            << "matched a pair that isn't allowed: (" << m.row << ", " << m.col << ")";
    }
    for (const std::size_t r : a.unmatched_rows)
    {
        ASSERT_LT(r, rows);
        ++row_seen[r];
    }
    for (const std::size_t c : a.unmatched_cols)
    {
        ASSERT_LT(c, cols);
        ++col_seen[c];
    }

    for (std::size_t r = 0; r < rows; ++r)
    {
        EXPECT_EQ(row_seen[r], 1) << "row " << r;
    }
    for (std::size_t c = 0; c < cols; ++c)
    {
        EXPECT_EQ(col_seen[c], 1) << "col " << c;
    }
}

// the best answer found by trying every assignment: the most allowed matches, then the lowest
// total. Returns {match count, total cost}. Only for small matrices, it tries n! orderings
std::pair<std::size_t, double> brute_force(const Eigen::MatrixXd& cost)
{
    const auto rows = static_cast<std::size_t>(cost.rows());
    const auto cols = static_cast<std::size_t>(cost.cols());
    const std::size_t n = std::max(rows, cols);

    // perm[r] is the column row r takes. Rows or columns past the real matrix, and pairs that
    // aren't allowed, count as unmatched. Every partial matching appears in some ordering
    std::vector<std::size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);

    std::size_t best_count = 0;
    double best_total = 0.0;
    do
    {
        std::size_t count = 0;
        double total = 0.0;
        for (std::size_t r = 0; r < rows; ++r)
        {
            if (perm[r] >= cols)
            {
                continue;
            }
            const double c = cost(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(perm[r]));
            if (std::isfinite(c))
            {
                ++count;
                total += c;
            }
        }
        if (count > best_count || (count == best_count && total < best_total))
        {
            best_count = count;
            best_total = total;
        }
    } while (std::ranges::next_permutation(perm).found);

    return {best_count, best_total};
}

// a matrix built row by row, easier to read in a test than Eigen's comma initializer
Eigen::MatrixXd matrix(std::initializer_list<std::initializer_list<double>> rows)
{
    const auto n_rows = static_cast<Eigen::Index>(rows.size());
    const auto n_cols = static_cast<Eigen::Index>(n_rows == 0 ? 0 : rows.begin()->size());
    Eigen::MatrixXd m(n_rows, n_cols);
    Eigen::Index r = 0;
    for (const auto& row : rows)
    {
        Eigen::Index c = 0;
        for (const double v : row)
        {
            m(r, c++) = v;
        }
        ++r;
    }
    return m;
}

} // namespace

// ---- sizes ----

TEST(Association, EmptyMatrixGivesNothing)
{
    const Eigen::MatrixXd cost(0, 0);
    const auto a = rt::assoc::solve(cost);

    EXPECT_TRUE(a.matches.empty());
    EXPECT_TRUE(a.unmatched_rows.empty());
    EXPECT_TRUE(a.unmatched_cols.empty());
}

TEST(Association, NoTracksLeavesEveryClusterUnmatched)
{
    const Eigen::MatrixXd cost(0, 3);
    const auto a = rt::assoc::solve(cost);

    EXPECT_TRUE(a.matches.empty());
    EXPECT_TRUE(a.unmatched_rows.empty());
    EXPECT_EQ(a.unmatched_cols, (Indices{0, 1, 2}));
}

TEST(Association, NoClustersLeavesEveryTrackUnmatched)
{
    const Eigen::MatrixXd cost(3, 0);
    const auto a = rt::assoc::solve(cost);

    EXPECT_TRUE(a.matches.empty());
    EXPECT_EQ(a.unmatched_rows, (Indices{0, 1, 2}));
    EXPECT_TRUE(a.unmatched_cols.empty());
}

TEST(Association, SingleAllowedPairMatches)
{
    const auto a = rt::assoc::solve(matrix({{3.5}}));

    EXPECT_EQ(pairs(a), (Pairs{{0, 0}}));
    EXPECT_TRUE(a.unmatched_rows.empty());
    EXPECT_TRUE(a.unmatched_cols.empty());
}

TEST(Association, SingleForbiddenPairStaysUnmatched)
{
    const auto a = rt::assoc::solve(matrix({{kInf}}));

    EXPECT_TRUE(a.matches.empty());
    EXPECT_EQ(a.unmatched_rows, (Indices{0}));
    EXPECT_EQ(a.unmatched_cols, (Indices{0}));
}

// ---- finding the best total ----

TEST(Association, TakesTheCheapestPairsWhenTheyDontConflict)
{
    const auto cost = matrix({
        {1.0, 9.0, 9.0},
        {9.0, 1.0, 9.0},
        {9.0, 9.0, 1.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 0}, {1, 1}, {2, 2}}));
    expect_valid(cost, a);
}

TEST(Association, FindsTheOrderWhenMatchesAreNotInRowOrder)
{
    const auto cost = matrix({
        {9.0, 9.0, 1.0},
        {1.0, 9.0, 9.0},
        {9.0, 1.0, 9.0},
    });

    EXPECT_EQ(pairs(rt::assoc::solve(cost)), (Pairs{{0, 2}, {1, 0}, {2, 1}}));
}

TEST(Association, BeatsGreedy)
{
    // greedy takes the cheapest pair first, (0, 0) at 1, which leaves (1, 1) at 100: total 101.
    // the best is (0, 1) + (1, 0): total 4
    const auto cost = matrix({
        {1.0, 2.0},
        {2.0, 100.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 1}, {1, 0}}));
    EXPECT_DOUBLE_EQ(total_cost(cost, a), 4.0);
}

TEST(Association, GivesUpARowsCheapestColumnWhenThatLowersTheTotal)
{
    // row 1's cheapest is column 1 at 0, but row 0 needs column 1 more. The best total, 5, gives
    // row 1 column 0 instead
    const auto cost = matrix({
        {4.0, 1.0, 3.0},
        {2.0, 0.0, 5.0},
        {3.0, 2.0, 2.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 1}, {1, 0}, {2, 2}}));
    EXPECT_DOUBLE_EQ(total_cost(cost, a), 5.0);
}

TEST(Association, WorksWithNegativeCosts)
{
    // a cost like d^2 + ln det S can be negative
    const auto cost = matrix({
        {-1.0, -2.0},
        {-2.0, -100.0},
    });

    EXPECT_EQ(pairs(rt::assoc::solve(cost)), (Pairs{{0, 0}, {1, 1}}));
}

TEST(Association, AddingAConstantChangesNothing)
{
    // the best assignment depends only on differences between costs
    const auto cost = matrix({
        {4.0, 1.0, 3.0},
        {2.0, 0.0, 5.0},
        {3.0, 2.0, 2.0},
    });
    const Eigen::MatrixXd shifted = cost.array() + 1000.0;

    EXPECT_EQ(pairs(rt::assoc::solve(shifted)), pairs(rt::assoc::solve(cost)));
}

// ---- rectangular ----

TEST(Association, MoreTracksThanClustersLeavesTheWorstTracksUnmatched)
{
    const auto cost = matrix({
        {5.0, 5.0},
        {1.0, 9.0},
        {9.0, 1.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{1, 0}, {2, 1}}));
    EXPECT_EQ(a.unmatched_rows, (Indices{0}));
    EXPECT_TRUE(a.unmatched_cols.empty());
}

TEST(Association, MoreClustersThanTracksLeavesTheWorstClustersUnmatched)
{
    const auto cost = matrix({
        {5.0, 1.0, 9.0},
        {5.0, 9.0, 1.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 1}, {1, 2}}));
    EXPECT_TRUE(a.unmatched_rows.empty());
    EXPECT_EQ(a.unmatched_cols, (Indices{0}));
}

TEST(Association, TallMatrixStillFindsTheBestTotal)
{
    // the same conflict as BeatsGreedy, with a spare row that shouldn't take part
    const auto cost = matrix({
        {1.0, 2.0},
        {50.0, 50.0},
        {2.0, 100.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 1}, {2, 0}}));
    EXPECT_EQ(a.unmatched_rows, (Indices{1}));
}

// ---- pairs that aren't allowed ----

TEST(Association, NeverMatchesAForbiddenPair)
{
    const auto cost = matrix({
        {kInf, 1.0},
        {1.0, kInf},
    });

    EXPECT_EQ(pairs(rt::assoc::solve(cost)), (Pairs{{0, 1}, {1, 0}}));
}

TEST(Association, TrackWithNothingInItsGateStaysUnmatched)
{
    const auto cost = matrix({
        {1.0, 9.0},
        {kInf, kInf},
        {9.0, 1.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 0}, {2, 1}}));
    EXPECT_EQ(a.unmatched_rows, (Indices{1}));
    EXPECT_TRUE(a.unmatched_cols.empty());
}

TEST(Association, ClusterInNoTracksGateStaysUnmatched)
{
    const auto cost = matrix({
        {1.0, kInf, 9.0},
        {9.0, kInf, 1.0},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 0}, {1, 2}}));
    EXPECT_TRUE(a.unmatched_rows.empty());
    EXPECT_EQ(a.unmatched_cols, (Indices{1}));
}

TEST(Association, ForcedOntoAForbiddenPairReportsBothUnmatched)
{
    // both rows only allow column 0, so one of them can't match. Being square doesn't force the
    // other onto column 1
    const auto cost = matrix({
        {1.0, kInf},
        {2.0, kInf},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_EQ(pairs(a), (Pairs{{0, 0}}));
    EXPECT_EQ(a.unmatched_rows, (Indices{1}));
    EXPECT_EQ(a.unmatched_cols, (Indices{1}));
}

TEST(Association, EverythingForbiddenMatchesNothing)
{
    const auto cost = matrix({
        {kInf, kInf, kInf},
        {kInf, kInf, kInf},
    });
    const auto a = rt::assoc::solve(cost);

    EXPECT_TRUE(a.matches.empty());
    EXPECT_EQ(a.unmatched_rows, (Indices{0, 1}));
    EXPECT_EQ(a.unmatched_cols, (Indices{0, 1, 2}));
}

TEST(Association, PrefersMoreMatchesOverALowerTotal)
{
    // one match at 0.1, or two at 9 each. Two matches wins: an extra match always beats a
    // cheaper total
    const auto cost = matrix({
        {0.1, 9.0},
        {9.0, kInf},
    });

    EXPECT_EQ(pairs(rt::assoc::solve(cost)), (Pairs{{0, 1}, {1, 0}}));
}

TEST(Association, LargeCostsStillPreferMoreMatches)
{
    // the solver's stand-in for "not allowed" must be bigger than any real difference in totals,
    // however large the costs are
    const auto cost = matrix({
        {0.0, 1e12},
        {1e12, kInf},
    });

    EXPECT_EQ(pairs(rt::assoc::solve(cost)), (Pairs{{0, 1}, {1, 0}}));
}

// ---- bad input ----

TEST(Association, ThrowsOnNaN)
{
    const auto cost = matrix({
        {1.0, std::nan("")},
        {2.0, 3.0},
    });

    EXPECT_THROW(static_cast<void>(rt::assoc::solve(cost)), std::runtime_error);
}

TEST(Association, ThrowsOnNegativeInfinity)
{
    const auto cost = matrix({
        {1.0, -kInf},
        {2.0, 3.0},
    });

    EXPECT_THROW(static_cast<void>(rt::assoc::solve(cost)), std::runtime_error);
}

// ---- against brute force ----

TEST(Association, MatchesBruteForceOnRandomMatrices)
{
    // random sizes up to 6 x 6, with a quarter of the pairs not allowed and costs that can be
    // negative. Compares the number of matches and the total with trying every assignment.
    // Costs are continuous, so ties (two equally good answers) don't happen
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> size(0, 6);
    std::uniform_real_distribution<double> value(-5.0, 20.0);
    std::bernoulli_distribution forbidden(0.25);

    for (int trial = 0; trial < 500; ++trial)
    {
        const int rows = size(rng);
        const int cols = size(rng);
        Eigen::MatrixXd cost(rows, cols);
        for (Eigen::Index r = 0; r < cost.rows(); ++r)
        {
            for (Eigen::Index c = 0; c < cost.cols(); ++c)
            {
                cost(r, c) = forbidden(rng) ? kInf : value(rng);
            }
        }

        const auto a = rt::assoc::solve(cost);
        const auto [best_count, best_total] = brute_force(cost);

        SCOPED_TRACE(::testing::Message() << "trial " << trial << ", cost:\n" << cost);
        expect_valid(cost, a);
        EXPECT_EQ(a.matches.size(), best_count);
        EXPECT_NEAR(total_cost(cost, a), best_total, 1e-9);
    }
}

TEST(Association, HandlesAFrameSizedProblem)
{
    // larger than any real frame: 40 tracks and 60 clusters, mostly outside each other's gates.
    // Too big for brute force, so this checks the result is valid and every track that has a
    // cluster to itself gets one
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> value(0.0, 9.0);
    std::bernoulli_distribution in_gate(0.1);

    Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(40, 60, kInf);
    for (Eigen::Index r = 0; r < cost.rows(); ++r)
    {
        cost(r, r) = value(rng); // each track has its own cluster in its gate
        for (Eigen::Index c = 0; c < cost.cols(); ++c)
        {
            if (c != r && in_gate(rng))
            {
                cost(r, c) = value(rng);
            }
        }
    }

    const auto a = rt::assoc::solve(cost);

    expect_valid(cost, a);
    EXPECT_EQ(a.matches.size(), 40U);
    EXPECT_EQ(a.unmatched_cols.size(), 20U);
}
