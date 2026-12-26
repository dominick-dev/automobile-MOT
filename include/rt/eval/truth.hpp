#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace rt::eval
{

/* Truth Data Types */
struct TruthDetection
{
    std::int64_t t_us{};     // us
    double x_seq{};          // x pos in sequence frame, meters
    double y_seq{};          // y pos in sequence frame, meters
    std::int64_t track_id{}; // dynamic obj id
    std::int64_t label_id{}; // semantic class detection belongs to
};

struct TruthObject
{
    std::int64_t obj_id{};    // unique id assigned to given object
    std::int64_t obj_class{}; // class assigned to given object
    double x_seq{};           // x pos in sequence frame, meters
    double y_seq{};           // y pos in sequence frame, meters
    bool filled{};            // if position is filled in (true) or real (false)
};

struct TruthFrame
{
    std::int64_t frame_idx{};      // frame counter, zero indexed
    std::vector<TruthObject> objs; // real objects in frame
};

[[nodiscard]]
std::vector<TruthDetection> load_labels(const std::filesystem::path& h5_path);

[[nodiscard]]
std::vector<TruthFrame> build_ground_truth(const std::vector<TruthDetection>& dets);

} // namespace rt::eval
