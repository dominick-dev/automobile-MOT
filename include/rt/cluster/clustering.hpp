#pragma once

#include "rt/configs.hpp"
#include "rt/types.hpp"

namespace rt
{

[[nodiscard]]
ClusterFrame cluster_detections(SeqFrame seq_frame, const ClusterConfig& cfg);

}
