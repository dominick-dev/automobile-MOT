// Tests for reading the ground-truth labels (docs/conventions.md, "Run mode vs. eval mode").
//
// API under test (include/rt/eval/truth.hpp):
//   std::vector<TruthDetection> load_labels(const std::filesystem::path& h5_path)
//
// The rules:
//   - every row of radar_data becomes one TruthDetection, in the file's order, static ones too
//   - the file's track_id is 32 characters of text. Each different one gets its own number, the
//     same every time it appears. Which number doesn't matter

#include "rt/eval/truth.hpp"

#include <gtest/gtest.h>
#include <highfive/H5DataType.hpp>
#include <highfive/H5File.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{

using rt::eval::build_ground_truth;
using rt::eval::load_labels;

constexpr int kCar = 0;
constexpr int kPedestrian = 7;
constexpr int kStatic = 11;

// one row as the dataset stores it, with two columns load_labels doesn't need
struct LabelRow
{
    std::int64_t timestamp{};
    float vr{};
    float x_seq{};
    float y_seq{};
    std::array<char, 32> uuid{};
    std::array<char, 32> track_id{};
    std::uint8_t label_id{};
};

HighFive::CompoundType make_label_row()
{
    using HighFive::create_datatype;
    const HighFive::FixedLengthStringType text(32, HighFive::StringPadding::NullPadded);
    return {{
                {"timestamp", create_datatype<std::int64_t>(), offsetof(LabelRow, timestamp)},
                {"vr", create_datatype<float>(), offsetof(LabelRow, vr)},
                {"x_seq", create_datatype<float>(), offsetof(LabelRow, x_seq)},
                {"y_seq", create_datatype<float>(), offsetof(LabelRow, y_seq)},
                {"uuid", text, offsetof(LabelRow, uuid)},
                {"track_id", text, offsetof(LabelRow, track_id)},
                {"label_id", create_datatype<std::uint8_t>(), offsetof(LabelRow, label_id)},
            },
            sizeof(LabelRow)};
}

} // namespace

HIGHFIVE_REGISTER_TYPE(LabelRow, make_label_row)

namespace
{

// ids the same length as the dataset's
const std::string kIdA = "f9d37106994611e8b709080027db4947";
const std::string kIdB = "a27c0410994611e8b709080027db4947";

// a row, with a blank id if none is given, like the dataset's static points
LabelRow row(std::int64_t t_us, float x, float y, int label, const std::string& id = "")
{
    LabelRow r{};
    r.timestamp = t_us;
    r.vr = 99.0F;
    r.x_seq = x;
    r.y_seq = y;
    r.uuid.fill('u');
    std::ranges::copy(id, r.track_id.begin());
    r.label_id = static_cast<std::uint8_t>(label);
    return r;
}

// Gives each test its own empty scratch directory, removed afterwards.
class LoadLabels : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() / (std::string("rt_tests_LoadLabels_") + info->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }

    void TearDown() override
    {
        fs::remove_all(dir_);
    }

    // writes the rows to a radar_data.h5 and loads it back
    [[nodiscard]]
    std::vector<rt::eval::TruthDetection> write_and_load(const std::vector<LabelRow>& rows) const
    {
        const fs::path path = dir_ / "radar_data.h5";
        {
            HighFive::File f(path.string(), HighFive::File::Truncate);
            f.createDataSet("radar_data", rows);
        }
        return load_labels(path);
    }

    fs::path dir_;
};

} // namespace

TEST_F(LoadLabels, CopiesTimePositionAndClass)
{
    const auto dets = write_and_load({
        row(1'538'000'000'123'456, 1234.5F, -67.25F, kPedestrian, kIdA),
        row(1'538'000'000'123'457, -8.0F, 9.5F, kCar, kIdB),
    });

    ASSERT_EQ(dets.size(), 2U);
    EXPECT_EQ(dets[0].t_us, 1'538'000'000'123'456);
    EXPECT_DOUBLE_EQ(dets[0].x_seq, 1234.5);
    EXPECT_DOUBLE_EQ(dets[0].y_seq, -67.25);
    EXPECT_EQ(dets[0].label_id, kPedestrian);
    EXPECT_EQ(dets[1].t_us, 1'538'000'000'123'457);
    EXPECT_DOUBLE_EQ(dets[1].x_seq, -8.0);
    EXPECT_DOUBLE_EQ(dets[1].y_seq, 9.5);
    EXPECT_EQ(dets[1].label_id, kCar);
}

TEST_F(LoadLabels, SameIdGetsTheSameNumber)
{
    const auto dets = write_and_load({
        row(1, 0.0F, 0.0F, kCar, kIdA),
        row(2, 0.0F, 0.0F, kPedestrian, kIdB),
        row(3, 0.0F, 0.0F, kCar, kIdA),
        row(4, 0.0F, 0.0F, kPedestrian, kIdB),
    });

    ASSERT_EQ(dets.size(), 4U);
    EXPECT_EQ(dets[0].track_id, dets[2].track_id);
    EXPECT_EQ(dets[1].track_id, dets[3].track_id);
    EXPECT_NE(dets[0].track_id, dets[1].track_id);
}

TEST_F(LoadLabels, ReadsAllThirtyTwoCharactersOfAnId)
{
    // two ids that only differ in their last character
    std::string other = kIdA;
    other.back() = 'x';
    const auto dets =
        write_and_load({row(1, 0.0F, 0.0F, kCar, kIdA), row(2, 0.0F, 0.0F, kCar, other)});

    ASSERT_EQ(dets.size(), 2U);
    EXPECT_NE(dets[0].track_id, dets[1].track_id);
}

TEST_F(LoadLabels, KeepsEveryRowInOrder)
{
    // static points and ones without a position are for build_ground_truth to deal with
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    const auto dets = write_and_load({
        row(10, 1.0F, 0.0F, kStatic),
        row(10, 2.0F, 0.0F, kCar, kIdA),
        row(20, kNan, kNan, kStatic),
        row(30, 4.0F, 0.0F, kCar, kIdA),
    });

    ASSERT_EQ(dets.size(), 4U);
    EXPECT_DOUBLE_EQ(dets[0].x_seq, 1.0);
    EXPECT_EQ(dets[0].label_id, kStatic);
    EXPECT_DOUBLE_EQ(dets[1].x_seq, 2.0);
    EXPECT_TRUE(std::isnan(dets[2].x_seq));
    EXPECT_EQ(dets[2].t_us, 20);
    EXPECT_DOUBLE_EQ(dets[3].x_seq, 4.0);
}

TEST_F(LoadLabels, ThrowsOnMissingFile)
{
    EXPECT_THROW((void)load_labels(dir_ / "nothing_here.h5"), std::exception);
}

// Loads a real sequence and builds its ground truth. The expected numbers were counted separately
// in Python
TEST(LoadLabelsRealData, MatchesSequence1)
{
    const char* root = std::getenv("RT_DATA_DIR");
    const fs::path path =
        root == nullptr ? fs::path{} : fs::path(root) / "sequence_1" / "radar_data.h5";
    if (!fs::exists(path))
    {
        GTEST_SKIP() << "RT_DATA_DIR not set or sequence_1 missing";
    }

    const auto dets = load_labels(path);
    EXPECT_EQ(dets.size(), 555'979U);

    std::set<std::int64_t> ids;
    std::size_t moving = 0;
    for (const auto& d : dets)
    {
        if (d.label_id != kStatic)
        {
            ids.insert(d.track_id);
            ++moving;
        }
    }
    EXPECT_EQ(moving, 19'598U);
    EXPECT_EQ(ids.size(), 24U);

    const auto frames = build_ground_truth(dets);
    std::size_t real = 0;
    std::size_t filled = 0;
    for (const auto& frame : frames)
    {
        for (const auto& obj : frame.objs)
        {
            ++(obj.filled ? filled : real);
        }
    }
    EXPECT_EQ(frames.size(), 1'154U);
    EXPECT_EQ(real, 2'555U);
    EXPECT_EQ(filled, 76U);
}
