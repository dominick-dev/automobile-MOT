// Motion classification: keeps only detections whose compensated Doppler shows they are moving.
// How the threshold was picked is under "Static/moving split" in docs/conventions.md.

#include "rt/motion/motion_classification.hpp"
#include "rt/types.hpp"

#include <cmath>

namespace rt
{

SeqFrame classify_motion(SeqFrame seq_frame)
{
    std::erase_if(seq_frame.detections, [](const SeqDetection& det)
                  // ensure NaN fails comparison as well
                  { return !(std::abs(det.vr_comp) > kMovingVrThreshold); });

    return seq_frame;
}

} // namespace rt
