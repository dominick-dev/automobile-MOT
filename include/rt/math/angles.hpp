#pragma once

#include <cmath>
#include <numbers>

namespace rt
{

inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

// Wraps an angle in radians into [-pi, pi): +pi comes back as -pi. Rounding can still return
// exactly +pi for inputs a hair below -pi; cos and sin are the same either way.
[[nodiscard]]
inline double wrap_to_pi(double rad) noexcept
{
    double wrapped = std::fmod(rad + std::numbers::pi, kTwoPi);

    if (wrapped < 0.0)
    {
        wrapped += kTwoPi;
    }

    return wrapped - std::numbers::pi;
}

} // namespace rt
