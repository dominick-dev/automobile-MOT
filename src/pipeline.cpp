// Pipeline: runs a recorded sequence through every stage, from sensor messages to tracks.
// Never reads the labels, so run and eval get the same result.

#include "rt/pipeline.hpp"
#include "rt/cluster/clustering.hpp"
#include "rt/configs.hpp"
#include "rt/frame/frame_assembler.hpp"
#include "rt/geometry/geometry.hpp"
#include "rt/io/loader.hpp"
#include "rt/motion/motion_classification.hpp"
#include "rt/track/tracker.hpp"
#include "rt/types.hpp"

#include <utility>

namespace rt
{

RunInfo pipeline(const std::filesystem::path& h5_path, const SensorArray& sensors,
                 const PipelineConfig& cfg)
{
    RunInfo info{};

    RadarScenesSource source(h5_path);
    FrameAssembler assembler;
    // a new tracker each time, so tracks never carry over between sequences
    Tracker tracker(cfg.tracker_cfg);

    // main loop, consume sensor messages one by one and process
    while (auto curr_msg = source.next())
    {
        assembler.push(std::move(*curr_msg));
        while (auto raw_frame = assembler.pop_ready())
        {
            rt::SeqFrame seq_frame = rt::process_geometry(*raw_frame, sensors);
            rt::SeqFrame mot_frame = rt::classify_motion(std::move(seq_frame), cfg.motion_cfg);
            rt::ClusterFrame clusters =
                rt::cluster_detections(std::move(mot_frame), cfg.cluster_cfg);
            rt::TrackFrame trk_frame = tracker.process(clusters);
            info.frames.push_back(std::move(trk_frame));
        }
    }

    info.dropped_frames = assembler.dropped_frames();

    return info;
}

} // namespace rt
