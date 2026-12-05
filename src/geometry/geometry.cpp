// Geometry stage: places each detection in the sequence frame and removes the ego's own
// motion from its radial velocity. Frames, signs and formulas follow docs/conventions.md.

#include "rt/geometry/geometry.hpp"
#include "rt/math/angles.hpp"
#include "rt/types.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace rt
{

namespace
{

// a detection in the car frame: position, and line-of-sight angle from the car's +x axis
struct CarDetection
{
    double x{}, y{}, az{};
};

// a position in the sequence frame
struct SeqPosition
{
    double x{}, y{};
};

// Ego state at t_s, linearly interpolated between the odometry samples on either side of it
// Throws rather than extrapolating when t_s is outside the samples time span
[[nodiscard]]
EgoState interpolate_ego(const std::vector<EgoState>& egos, const double t_s)
{
    if (egos.empty())
    {
        throw std::runtime_error("ERROR: geometry has no odometry samples to interpolate at t=" +
                                 std::to_string(t_s) + " s");
    }

    if (t_s < egos.front().t_s)
    {
        throw std::runtime_error("ERROR: geometry has no odometry before t=" + std::to_string(t_s) +
                                 " s (first sample at " + std::to_string(egos.front().t_s) + " s)");
    }

    // upper_bound finds nothing after the last sample, so an exact hit on it is handled here
    if (t_s == egos.back().t_s)
    {
        return egos.back();
    }

    // first sample strictly after t_s; the one before it is at or before t_s
    auto after_it = std::ranges::upper_bound(egos, t_s, {}, &EgoState::t_s);

    if (after_it == egos.end())
    {
        throw std::runtime_error("ERROR: geometry has no odometry after t=" + std::to_string(t_s) +
                                 " s (last sample at " + std::to_string(egos.back().t_s) + " s)");
    }

    const auto& before = *std::prev(after_it);
    const auto& after = *after_it;

    const double f = (t_s - before.t_s) / (after.t_s - before.t_s);

    return EgoState{
        .t_s = t_s,
        .x_seq = std::lerp(before.x_seq, after.x_seq, f),
        .y_seq = std::lerp(before.y_seq, after.y_seq, f),
        .yaw_seq = wrap_to_pi(before.yaw_seq + (f * wrap_to_pi(after.yaw_seq - before.yaw_seq))),
        .vx = std::lerp(before.vx, after.vx, f),
        .yaw_rate = std::lerp(before.yaw_rate, after.yaw_rate, f),
    };
}

// sensor -> car: rotate by the mount yaw, then offset by the mount position
[[nodiscard]]
CarDetection sensor_to_car(const SensorMount& mount, const RawDetection& det)
{
    const double az_car = det.azimuth_sc + mount.yaw;

    return CarDetection{
        .x = mount.x + (det.range_sc * std::cos(az_car)),
        .y = mount.y + (det.range_sc * std::sin(az_car)),
        .az = az_car,
    };
}

// car -> sequence: the car's forward and left axes expressed in the sequence frame
[[nodiscard]]
SeqPosition car_to_seq(const EgoState& car_pose, const CarDetection& car_det)
{
    const double sin_yaw = std::sin(car_pose.yaw_seq);
    const double cos_yaw = std::cos(car_pose.yaw_seq);

    const double forward_x = cos_yaw;
    const double forward_y = sin_yaw;
    const double left_x = -sin_yaw;
    const double left_y = cos_yaw;

    const double offset_x = (car_det.x * forward_x) + (car_det.y * left_x);
    const double offset_y = (car_det.x * forward_y) + (car_det.y * left_y);

    return SeqPosition{.x = offset_x + car_pose.x_seq, .y = offset_y + car_pose.y_seq};
}

// vr compensation: remove the sensor's own motion so static targets read ~0
// Done in the car frame so it uses az_car
[[nodiscard]]
double compensate_vr(const EgoState& ego_at_det, const double det_vr, const SensorMount& mount,
                     const double az_car)
{
    const double sensor_vx = ego_at_det.vx - (ego_at_det.yaw_rate * mount.y);
    const double sensor_vy = ego_at_det.yaw_rate * mount.x;

    return det_vr + (sensor_vx * std::cos(az_car)) + (sensor_vy * std::sin(az_car));
}

} // namespace

SeqFrame process_geometry(const RawFrame& raw_frame, const SensorArray& sensors)
{
    SeqFrame seq_frame;

    seq_frame.frame_idx = raw_frame.frame_idx;
    seq_frame.frame_time = raw_frame.frame_time;
    seq_frame.detections.reserve(raw_frame.detections.size());

    // frame pose at the window midpoint, set even when the frame has no detections
    seq_frame.ego_state = interpolate_ego(raw_frame.ego_states, raw_frame.frame_time);

    for (const auto& det : raw_frame.detections)
    {
        if (det.sensor_id == 0 || det.sensor_id > kMaxSensors)
        {
            throw std::runtime_error(
                "ERROR: geometry got sensor_id=" + std::to_string(det.sensor_id) +
                ", expected 1 to " + std::to_string(kMaxSensors));
        }
        const auto& mount = sensors[det.sensor_id - 1]; // ids are 1-based

        // pose at the detection's own time, not the frame time
        const EgoState ego_at_det = interpolate_ego(raw_frame.ego_states, det.t_s);

        const CarDetection car_det = sensor_to_car(mount, det);

        const SeqPosition seq_pos = car_to_seq(ego_at_det, car_det);

        const double vr_comp = compensate_vr(ego_at_det, det.vr, mount, car_det.az);
        const double bearing_seq = wrap_to_pi(car_det.az + ego_at_det.yaw_seq);

        seq_frame.detections.push_back(SeqDetection{
            .t_s = det.t_s,
            .sensor_id = det.sensor_id,
            .x_seq = seq_pos.x,
            .y_seq = seq_pos.y,
            .range = det.range_sc,
            .bearing_seq = bearing_seq,
            .rcs = det.rcs,
            .vr_comp = vr_comp,
        });
    }

    return seq_frame;
}

} // namespace rt
