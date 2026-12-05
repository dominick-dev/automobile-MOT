#include "rt/math/angles.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

namespace
{

constexpr double kTol = 1e-12;
constexpr double kPi = std::numbers::pi;

} // namespace

TEST(WrapToPiTest, LeavesAnglesAlreadyInRangeUnchanged)
{
    for (const double rad : {0.0, 1.0, -1.0, 3.0, -3.0, kPi / 2.0, -kPi / 2.0})
    {
        EXPECT_NEAR(rt::wrap_to_pi(rad), rad, kTol) << "rad=" << rad;
    }
}

TEST(WrapToPiTest, MapsBothPiEndpointsToMinusPi)
{
    // the range is half-open, [-pi, pi): one representation for "facing backwards"
    EXPECT_NEAR(rt::wrap_to_pi(kPi), -kPi, kTol);
    EXPECT_NEAR(rt::wrap_to_pi(-kPi), -kPi, kTol);
}

TEST(WrapToPiTest, WrapsPositiveAnglesPastPi)
{
    EXPECT_NEAR(rt::wrap_to_pi(3.0 * kPi / 2.0), -kPi / 2.0, kTol);
    EXPECT_NEAR(rt::wrap_to_pi(2.0 * kPi), 0.0, kTol);
    EXPECT_NEAR(rt::wrap_to_pi(kPi + 0.1), -kPi + 0.1, kTol);
}

TEST(WrapToPiTest, WrapsNegativeAnglesPastMinusPi)
{
    // the negative side is where fmod's sign handling matters
    EXPECT_NEAR(rt::wrap_to_pi(-3.0 * kPi / 2.0), kPi / 2.0, kTol);
    EXPECT_NEAR(rt::wrap_to_pi(-2.0 * kPi), 0.0, kTol);
    EXPECT_NEAR(rt::wrap_to_pi(-kPi - 0.1), kPi - 0.1, kTol);
}

TEST(WrapToPiTest, WrapsAnglesManyTurnsAway)
{
    // each 2pi of input costs a little precision, so the tolerance is looser here
    EXPECT_NEAR(rt::wrap_to_pi((7.0 * kPi) + 0.1), -kPi + 0.1, 1e-9);
    EXPECT_NEAR(rt::wrap_to_pi((-100.0 * 2.0 * kPi) + 0.5), 0.5, 1e-9);
}

TEST(WrapToPiTest, SweepStaysInRangeAndKeepsTheSameDirection)
{
    // wrapping must never change where the angle points, only how it is written
    // -50 to +50 rad in 0.01 steps; an integer counter so the steps don't accumulate error
    for (int i = -5000; i <= 5000; ++i)
    {
        const double rad = i * 0.01;
        const double wrapped = rt::wrap_to_pi(rad);
        // <= pi, not < pi: rounding can return exactly +pi for inputs a hair below -pi
        EXPECT_GE(wrapped, -kPi) << "rad=" << rad;
        EXPECT_LE(wrapped, kPi) << "rad=" << rad;
        EXPECT_NEAR(std::cos(wrapped), std::cos(rad), 1e-9) << "rad=" << rad;
        EXPECT_NEAR(std::sin(wrapped), std::sin(rad), 1e-9) << "rad=" << rad;
    }
}
