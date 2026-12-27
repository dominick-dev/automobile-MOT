#pragma once

#include "rt/types.hpp"

#include <ostream>
#include <vector>

namespace rt
{

void write_tracks(std::ostream& out, const std::vector<TrackFrame>& frames);

}
