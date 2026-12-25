#pragma once

// Definitions of types that cross pipeline stage boundaries
// Above rule may become unwieldy as more types are added, consider breaking up into stages later

#include <array>
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace rt
{

/* Loader Types */
inline constexpr std::size_t kMaxSensors = 4;

struct SensorMount
{
    double x{};   // meters
    double y{};   // meters
    double yaw{}; // radians, CCW from car +x
};

struct OdometrySample
{
    std::int64_t t_us{}; // us
    double x_seq{};      // position, meters
    double y_seq{};      // position, meters
    double yaw_seq{};    // heading, radians
    double vx{};         // forward velocity, m/s
    double yaw_rate{};   // CCW (+), rad/s
};

struct Measurement
{
    std::int64_t t_us{};      // us
    std::uint8_t sensor_id{}; // sensor that collected measurement
    double range_sc{};        // radial distance to detection, meters
    double azimuth_sc{};      // from sensor boresight, counterclockwise pos, radians
    double rcs{};             // dBsm
    double vr{};              // radial velocity, m/s, (-) means approaching
};

struct Scan
{
    std::uint8_t sensor_id{};              // scanning sensor id
    std::int64_t t_us{};                   // time of scan, us
    std::vector<Measurement> measurements; // raw measurements in scan
};

using SensorMessage = std::variant<Scan, OdometrySample>;
using SensorArray = std::array<rt::SensorMount, kMaxSensors>; // sensor id i is indexed to i - 1

/* FrameAssembler Types */
inline constexpr int64_t kFrameWindowSizeUs = 75'000; // 75,000 us == 75 ms

struct RawDetection
{
    double t_s{};             // time of collection, seconds
    std::uint8_t sensor_id{}; // sensor that collected measurement
    double range_sc{};        // radial distance to detection, meters
    double azimuth_sc{};      // from sensor boresight, counterclockwise pos, radians
    double rcs{};             // dBsm
    double vr{};              // radial velocity, m/s, (-) means approaching
};

struct EgoState
{
    double t_s{};      // time of collection, seconds
    double x_seq{};    // position, meters
    double y_seq{};    // position, meters
    double yaw_seq{};  // heading, radians
    double vx{};       // forward velocity, m/s
    double yaw_rate{}; // CCW (+), rad/s
};

struct RawFrame
{
    std::int64_t frame_idx{};             // frame counter, zero indexed
    double frame_time{};                  // overall frame time, seconds
    std::vector<RawDetection> detections; // detections in frame
    std::vector<EgoState> ego_states;     // odo samples in frame
};

/* Geometry Types */
struct SeqDetection
{
    double t_s{};             // time of collection, seconds
    std::uint8_t sensor_id{}; // sensor that collected measurement
    double x_seq{};           // x pos in sequence frame, meters
    double y_seq{};           // y pos in sequence frame, meters
    double range{};           // radial distance from sensor to detection, meters
    double bearing_seq{};     // line of sight angle in sequence frame
    double rcs{};             // dBsm
    double vr_comp{};         // compensated radial velocity, m/s, (-) means approaching
};

struct SeqFrame
{
    std::int64_t frame_idx{};             // frame counter, zero indexed
    double frame_time{};                  // overall frame time, seconds
    EgoState ego_state;                   // frame's ego_state at frame time
    std::vector<SeqDetection> detections; // detections in frame
};

/* Cluster Types */
struct Cluster
{
    double t_s{};                     // mean det time across members, seconds
    double seq_x{};                   // mean x pos across members, relative to seq frame, m
    double seq_y{};                   // mean y pos across members, relative to seq frame, m
    double vr_comp{};                 // median vr_comp across members, m/s
    std::vector<std::size_t> members; // indices of SeqDetection in clusters
};

struct ClusterFrame
{
    std::int64_t frame_idx{};             // frame counter, zero indexed
    double frame_time{};                  // overall frame time, seconds
    EgoState ego_state;                   // frame's ego_state at frame time
    std::vector<SeqDetection> detections; // detections in frame
    std::vector<Cluster> clusters;        // collection of clusters in frame
};

/* Tracker Types */
struct TrackedObject
{
    std::int64_t obj_id{};         // unique id assigned to given object
    double x_seq{};                // x pos in sequence frame, meters
    double y_seq{};                // y pos in sequence frame, meters
    double vx{};                   // velocity in x direction, m/s
    double vy{};                   // velocity in y direction, m/s
    std::size_t misses_in_a_row{}; // curr misses in a row count
};

struct TrackFrame
{
    std::int64_t frame_idx{};                // frame counter, zero indexed
    double frame_time{};                     // overall frame time, seconds
    EgoState ego_state;                      // frame's ego_state at frame time
    std::vector<TrackedObject> tracked_objs; // tracked objects in this frame
};

} // namespace rt
