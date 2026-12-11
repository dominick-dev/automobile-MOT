// Motion classification: keeps only detections whose compensated Doppler shows they are moving.
// How the threshold was picked is under "Static/moving split" in docs/conventions.md.

#include "rt/motion/motion_classification.hpp"
#include "rt/configs.hpp"
#include "rt/types.hpp"

#include <cmath>

namespace rt
{

SeqFrame classify_motion(SeqFrame seq_frame, const MotionConfig& cfg)
{
    // TODO: consider grabbing return value of erase_if (num det thrown away)
    std::erase_if(seq_frame.detections, [cfg](const SeqDetection& det)
                  // ensure NaN fails comparison as well
                  { return !(std::abs(det.vr_comp) > cfg.min_moving_vr); });

    return seq_frame;
}

} // namespace rt
