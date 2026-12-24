// Association: pairs tracks with clusters one-to-one at the lowest total cost, using the Hungarian
// algorithm. Pairs outside the gate are marked with an infinite cost and are never matched.

#include "rt/track/association.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::size_t kNobody = 0;

// Rows and columns count from 1 in here, so reading cost and writing the answer subtract 1
// Column 0 is a waiting seat, where a new row sits until it gets a real column
struct Hungarian_state
{
    std::vector<std::size_t> owner;     // row in each column
    std::vector<std::size_t> came_from; // previous column in the chain
    std::vector<double> row_price;      // for a seated pair, row_price + col_price = its cost
    std::vector<double> col_price;      // goes negative when rows compete for the column
    std::vector<double> best_extra;     // cheapest extra cost found to reach each column
    std::vector<bool> in_chain;         // columns already in the current chain
};

// shifts each row in the chain forward one column, starting from the free column at its end
void move(Hungarian_state& state, std::size_t chain_end)
{
    while (chain_end != 0)
    {
        const std::size_t prev = state.came_from[chain_end];
        state.owner[chain_end] = state.owner[prev];
        chain_end = prev;
    }
}

// finds the cheapest chain of moves that seats the new row, returns the free column it ends at
[[nodiscard]]
std::size_t plan(const Eigen::MatrixXd& cost, Hungarian_state& state)
{
    const auto n_cols = static_cast<std::size_t>(cost.cols());

    std::size_t chain_end = 0;

    while (state.owner[chain_end] != kNobody)
    {
        state.in_chain[chain_end] = true;
        const std::size_t chain_row = state.owner[chain_end];

        double cheapest = kInf;
        std::size_t cheapest_col = 0;
        for (std::size_t col = 1; col <= n_cols; col++)
        {
            if (state.in_chain[col])
            {
                continue;
            }

            const double extra =
                cost(static_cast<Eigen::Index>(chain_row) - 1, static_cast<Eigen::Index>(col) - 1) -
                state.row_price[chain_row] - state.col_price[col];
            if (extra < state.best_extra[col])
            {
                state.best_extra[col] = extra;
                state.came_from[col] = chain_end;
            }
            if (state.best_extra[col] < cheapest)
            {
                cheapest = state.best_extra[col];
                cheapest_col = col;
            }
        }

        // update prices so seated pairs stay at 0 extra cost
        for (std::size_t col = 0; col <= n_cols; col++)
        {
            if (state.in_chain[col])
            {
                state.row_price[state.owner[col]] += cheapest;
                state.col_price[col] -= cheapest;
            }
            else
            {
                state.best_extra[col] -= cheapest;
            }
        }

        chain_end = cheapest_col;
    }

    return chain_end;
}

// Hungarian algorithm
// Needs rows <= cols (so every row can get a column) and finite costs
[[nodiscard]]
std::vector<std::size_t> hungarian(const Eigen::MatrixXd& cost)
{
    const auto n_rows = static_cast<std::size_t>(cost.rows());
    const auto n_cols = static_cast<std::size_t>(cost.cols());

    Hungarian_state state{
        .owner = std::vector<std::size_t>(n_cols + 1, kNobody),
        .came_from = std::vector<std::size_t>(n_cols + 1, 0),
        .row_price = std::vector<double>(n_rows + 1, 0.0),
        .col_price = std::vector<double>(n_cols + 1, 0.0),
        .best_extra = std::vector<double>(n_cols + 1, kInf),
        .in_chain = std::vector<bool>(n_cols + 1, false),
    };

    for (std::size_t new_row = 1; new_row <= n_rows; new_row++)
    {
        state.best_extra.assign(n_cols + 1, kInf);
        state.in_chain.assign(n_cols + 1, false);

        state.owner[0] = new_row;

        const std::size_t chain_end = plan(cost, state);

        move(state, chain_end);
    }

    std::vector<std::size_t> col_of_row(n_rows);
    for (std::size_t col = 1; col <= n_cols; col++)
    {
        if (state.owner[col] != kNobody)
        {
            col_of_row[state.owner[col] - 1] = col - 1;
        }
    }
    return col_of_row;
}

[[nodiscard]]
Eigen::MatrixXd replace_inf(const Eigen::MatrixXd& cost)
{
    const auto n_rows = static_cast<std::size_t>(cost.rows());
    const auto n_cols = static_cast<std::size_t>(cost.cols());

    // find the lowest and highest allowed (finite) costs
    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();
    for (Eigen::Index c = 0; c < cost.cols(); c++)
    {
        for (Eigen::Index r = 0; r < cost.rows(); r++)
        {
            if (std::isfinite(cost(r, c)))
            {
                lowest = std::min(lowest, cost(r, c));
                highest = std::max(highest, cost(r, c));
            }
        }
    }

    // replace inf w/ "Big M" value (not_allowed_cost)
    // larger than any possible saving, so an allowed match is always preferred
    const auto max_matches = static_cast<double>(std::min(n_rows, n_cols));
    const double not_allowed_cost =
        std::isinf(lowest) ? 1.0 : (highest + (max_matches * (highest - lowest)) + 1.0);

    Eigen::MatrixXd finite_cost(cost);
    for (Eigen::Index c = 0; c < finite_cost.cols(); c++)
    {
        for (Eigen::Index r = 0; r < finite_cost.rows(); r++)
        {
            if (std::isinf(finite_cost(r, c)))
            {
                finite_cost(r, c) = not_allowed_cost;
            }
        }
    }

    return finite_cost;
}

[[nodiscard]]
std::vector<std::size_t> pick_cols(const Eigen::MatrixXd& finite_cost)
{
    const auto n_rows = static_cast<std::size_t>(finite_cost.rows());
    const auto n_cols = static_cast<std::size_t>(finite_cost.cols());

    if (n_rows > n_cols)
    {
        // the column each row got, or n_cols for none
        std::vector<std::size_t> col_for_row(n_rows, n_cols);

        // Hungarian needs rows <= cols, solve it the other way around,
        // with columns choosing rows then turn the answer back
        const std::vector<std::size_t> row_of_col = hungarian(finite_cost.transpose());
        for (std::size_t col = 0; col < n_cols; col++)
        {
            col_for_row[row_of_col[col]] = col;
        }

        return col_for_row;
    }

    return hungarian(finite_cost);
}

[[nodiscard]]
rt::assoc::Assignment build_output(const Eigen::MatrixXd& cost,
                                   const std::vector<std::size_t>& col_for_row)
{
    const auto n_rows = static_cast<std::size_t>(cost.rows());
    const auto n_cols = static_cast<std::size_t>(cost.cols());

    rt::assoc::Assignment out{};
    std::vector<bool> row_matched(n_rows, false);
    std::vector<bool> col_matched(n_cols, false);

    out.matches.reserve(std::min(n_rows, n_cols));
    out.unmatched_rows.reserve(n_rows);
    out.unmatched_cols.reserve(n_cols);

    // keep only pairs that were allowed
    for (std::size_t row = 0; row < n_rows; row++)
    {
        const std::size_t col = col_for_row[row];
        if (col != n_cols &&
            std::isfinite(cost(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col))))
        {
            out.matches.push_back(rt::assoc::Match{.row = row, .col = col});
            row_matched[row] = true;
            col_matched[col] = true;
        }
    }

    for (std::size_t row = 0; row < n_rows; row++)
    {
        if (!row_matched[row])
        {
            out.unmatched_rows.push_back(row);
        }
    }
    for (std::size_t col = 0; col < n_cols; col++)
    {
        if (!col_matched[col])
        {
            out.unmatched_cols.push_back(col);
        }
    }

    return out;
}

} // namespace

namespace rt::assoc
{

Assignment solve(const Eigen::MatrixXd& cost)
{
    // throw if cost has at least one Nan or negative inf value
    const bool has_nan = cost.array().isNaN().any();
    const bool has_neg_inf = (cost.array().isInf() && cost.array() < 0.0).any();
    if (has_nan || has_neg_inf)
    {
        throw std::runtime_error(
            "ERROR: association encountered cost matrix with NaN or neg inf value");
    }

    // replace inf w/ "Big M" value (not_allowed_cost)
    const Eigen::MatrixXd finite_cost(replace_inf(cost));

    const std::vector<std::size_t> col_for_row{pick_cols(finite_cost)};

    return build_output(cost, col_for_row);
}

} // namespace rt::assoc
