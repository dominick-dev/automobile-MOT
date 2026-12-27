// Track writer: saves the tracker's output as a CSV, one row per track per frame

#include "rt/io/track_writer.hpp"
#include "rt/types.hpp"

#include <format>
#include <ostream>
#include <vector>

namespace rt
{

void write_tracks(std::ostream& out, const std::vector<TrackFrame>& frames)
{
    out << "frame_idx,time_s,track_id,x_seq,y_seq,vx,vy,misses_in_a_row\n";

    for (const auto& frame : frames)
    {
        for (const auto& obj : frame.tracked_objs)
        {
            out << std::format("{},{:.3f},{},{:.3f},{:.3f},{:.3f},{:.3f},{}\n", frame.frame_idx,
                               frame.frame_time, obj.obj_id, obj.x_seq, obj.y_seq, obj.vx, obj.vy,
                               obj.misses_in_a_row);
        }
    }
}

} // namespace rt
