// Ground truth: turns labeled radar points into where each real object was in every frame
// Only used for scoring, the tracker never sees it

#include "rt/eval/truth.hpp"
#include "rt/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <highfive/H5DataType.hpp>
#include <highfive/H5File.hpp>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{

constexpr std::int64_t kStaticLabel = 11;  // the dataset's label for static points
constexpr std::int64_t kMaxFilledGap = 10; // frames, covers >99% of gaps in the dataset

struct LabelRow
{
    std::int64_t time{};       // "timestamp"
    double x{};                // "x_seq"
    double y{};                // "y_seq"
    std::array<char, 32> id{}; // "track_id"
    std::uint8_t label{};      // "label_id"
};

struct Total
{
    double sum_x{};           // sum of x positions in frame
    double sum_y{};           // sum of y positions in frame
    double count{};           // total dets count in frame
    std::int64_t obj_class{}; // object class label
};

HighFive::CompoundType make_label_row()
{
    using HighFive::create_datatype;
    return {
        {"timestamp", create_datatype<int64_t>(), offsetof(LabelRow, time)},
        {"x_seq", create_datatype<double>(), offsetof(LabelRow, x)},
        {"y_seq", create_datatype<double>(), offsetof(LabelRow, y)},
        {
            "track_id",
            HighFive::FixedLengthStringType(32, HighFive::StringPadding::NullPadded),
            offsetof(LabelRow, id),
        },
        {"label_id", create_datatype<std::uint8_t>(), offsetof(LabelRow, label)},
    };
}

} // namespace

HIGHFIVE_REGISTER_TYPE(LabelRow, make_label_row)

namespace rt::eval
{

// reads every labeled radar point in the file, in time order
std::vector<TruthDetection> load_labels(const std::filesystem::path& h5_path)
{
    HighFive::File f(h5_path.string(), HighFive::File::ReadOnly);

    const auto radar_ds = f.getDataSet("radar_data");

    std::vector<LabelRow> labels{};
    radar_ds.read(labels);

    std::map<std::array<char, 32>, std::int64_t> id_numbers{};
    std::vector<TruthDetection> truth{};
    truth.reserve(labels.size());

    // give each text id its own number, in order of first appearance
    for (const auto& row : labels)
    {
        const auto [entry, is_new] = id_numbers.try_emplace(row.id, std::ssize(id_numbers));
        truth.push_back(TruthDetection{
            .t_us = row.time,
            .x_seq = row.x,
            .y_seq = row.y,
            .track_id = entry->second,
            .label_id = row.label,
        });
    }

    return truth;
}

// where each object was in every frame, throws if dets isn't in time order
std::vector<TruthFrame> build_ground_truth(const std::vector<TruthDetection>& dets)
{
    // empty check
    if (dets.empty())
    {
        return std::vector<TruthFrame>{};
    }

    // out of order check
    if (!std::ranges::is_sorted(dets, {}, &TruthDetection::t_us))
    {
        throw std::runtime_error("ERROR: build_ground_truth encountered out of order detection");
    }

    const auto first_det_time = dets.front().t_us;
    const auto last_det_time = dets.back().t_us;

    const auto frame_of = [first_det_time](std::int64_t t_us)
    { return (t_us - first_det_time) / kFrameWindowSizeUs; };

    // one frame for every 75ms, even empty ones
    std::vector<TruthFrame> frames(frame_of(last_det_time) + 1);
    std::int64_t curr_frame_idx = 0;

    for (auto& frame : frames)
    {
        frame.frame_idx = curr_frame_idx;
        curr_frame_idx += 1;
    }

    // object id -> frame number -> running total
    std::map<std::int64_t, std::map<std::int64_t, Total>> totals{};
    for (const auto& det : dets)
    {
        if (det.label_id != kStaticLabel && (std::isfinite(det.x_seq) && std::isfinite(det.y_seq)))
        {
            const std::int64_t frame_num = frame_of(det.t_us);
            auto& total = totals[det.track_id][frame_num];
            total.sum_x += det.x_seq;
            total.sum_y += det.y_seq;
            total.count += 1;
            total.obj_class = det.label_id;
        }
    }

    // place each object at the average of its points
    for (const auto& [obj_id, obj_frames] : totals)
    {
        std::int64_t prev_frame = -1; // -1 until the object's first frame
        double prev_x = -1;
        double prev_y = -1;

        for (const auto& [frame_idx, total] : obj_frames)
        {
            const double av_x = total.sum_x / total.count;
            const double av_y = total.sum_y / total.count;
            const std::int64_t missing = frame_idx - prev_frame - 1;

            // fill a short gap with a straight line from the previous position
            if (prev_frame >= 0 && missing <= kMaxFilledGap)
            {
                const auto whole_trip = static_cast<double>(frame_idx - prev_frame);

                for (auto gap_frame = prev_frame + 1; gap_frame < frame_idx; gap_frame++)
                {
                    const auto steps_so_far = static_cast<double>(gap_frame - prev_frame);
                    const double fraction = steps_so_far / whole_trip;

                    const double x = std::lerp(prev_x, av_x, fraction);
                    const double y = std::lerp(prev_y, av_y, fraction);

                    frames[gap_frame].objs.push_back(TruthObject{
                        .obj_id = obj_id,
                        .obj_class = total.obj_class,
                        .x_seq = x,
                        .y_seq = y,
                        .filled = true,
                    });
                }
            }

            frames[frame_idx].objs.push_back(TruthObject{
                .obj_id = obj_id,
                .obj_class = total.obj_class,
                .x_seq = av_x,
                .y_seq = av_y,
            });

            prev_frame = frame_idx;
            prev_x = av_x;
            prev_y = av_y;
        }
    }

    return frames;
}

} // namespace rt::eval
