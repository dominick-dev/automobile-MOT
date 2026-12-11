#include "rt/configs.hpp"
#include "rt/io/config_loader.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace
{

// Gives each test its own empty scratch directory, removed afterwards.
class ConfigLoaderTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() /
               (std::string("rt_tests_") + info->test_suite_name() + "_" + info->name());
        fs::remove_all(dir_);
        fs::create_directories(dir_);
    }

    void TearDown() override
    {
        fs::remove_all(dir_);
    }

    // Writes `contents` to config.json in the scratch directory and returns its path.
    [[nodiscard]]
    fs::path write_cfg(const std::string& contents) const
    {
        const fs::path path = dir_ / "config.json";
        std::ofstream(path) << contents;
        return path;
    }

    // Expects load_cfg to throw std::runtime_error whose message contains `needle`, so a test
    // can't pass on an unrelated check that happens to throw first.
    static void expect_load_throws(const fs::path& path, const std::string& needle)
    {
        try
        {
            static_cast<void>(rt::load_cfg(path));
            ADD_FAILURE() << "expected load_cfg to throw (" << needle << ")";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
                << "message was: " << e.what();
        }
    }

    fs::path dir_;
};

} // namespace

TEST_F(ConfigLoaderTest, LoadsValidConfig)
{
    const auto cfg = rt::load_cfg(write_cfg(R"({"MotionConfig": {"min_moving_vr": 0.3}})"));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 0.3);
}

TEST_F(ConfigLoaderTest, AcceptsZeroThreshold)
{
    const auto cfg = rt::load_cfg(write_cfg(R"({"MotionConfig": {"min_moving_vr": 0}})"));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 0.0);
}

TEST_F(ConfigLoaderTest, AcceptsIntegerForDouble)
{
    // JSON stores 1 as an integer; it must still load into a double field
    const auto cfg = rt::load_cfg(write_cfg(R"({"MotionConfig": {"min_moving_vr": 1}})"));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 1.0);
}

TEST_F(ConfigLoaderTest, ThrowsOnMissingFile)
{
    expect_load_throws(dir_ / "nope.json", "could not open");
}

TEST_F(ConfigLoaderTest, ThrowsOnMalformedJsonWithPath)
{
    const auto path = write_cfg(R"({"MotionConfig": {)");
    expect_load_throws(path, "could not parse");
    expect_load_throws(path, path.string());
}

TEST_F(ConfigLoaderTest, ThrowsOnNonObjectTopLevel)
{
    expect_load_throws(write_cfg("[1, 2]"), "expected a JSON object");
}

TEST_F(ConfigLoaderTest, ThrowsOnMissingSection)
{
    expect_load_throws(write_cfg("{}"), "missing required section: MotionConfig");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownSection)
{
    expect_load_throws(write_cfg(R"({"MotionConfig": {"min_moving_vr": 0.3}, "MotoinConfig": {}})"),
                       "unknown key in config file: MotoinConfig");
}

TEST_F(ConfigLoaderTest, MisspelledSectionReportsTypoNotMissing)
{
    // the only section is misspelled: the error should name the typo
    expect_load_throws(write_cfg(R"({"MotoinConfig": {"min_moving_vr": 0.3}})"),
                       "unknown key in config file: MotoinConfig");
}

TEST_F(ConfigLoaderTest, ThrowsOnNonObjectSection)
{
    expect_load_throws(write_cfg(R"({"MotionConfig": 5})"),
                       "expected MotionConfig to be an object");
    expect_load_throws(write_cfg(R"({"MotionConfig": [1]})"),
                       "expected MotionConfig to be an object");
}

TEST_F(ConfigLoaderTest, ThrowsOnMissingKey)
{
    expect_load_throws(write_cfg(R"({"MotionConfig": {}})"),
                       "missing required config: MotionConfig.min_moving_vr");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownKey)
{
    expect_load_throws(
        write_cfg(R"({"MotionConfig": {"min_moving_vr": 0.3, "min_movng_vr": 0.5}})"),
        "unknown key in MotionConfig: min_movng_vr");
}

TEST_F(ConfigLoaderTest, MisspelledKeyReportsTypoNotMissing)
{
    // the only key is misspelled: the error should name the typo
    expect_load_throws(write_cfg(R"({"MotionConfig": {"min_movng_vr": 0.3}})"),
                       "unknown key in MotionConfig: min_movng_vr");
}

TEST_F(ConfigLoaderTest, ThrowsOnWrongType)
{
    expect_load_throws(write_cfg(R"({"MotionConfig": {"min_moving_vr": "0.3"}})"),
                       "Expected number, found string");
    expect_load_throws(write_cfg(R"({"MotionConfig": {"min_moving_vr": true}})"),
                       "Expected number, found boolean");
    expect_load_throws(write_cfg(R"({"MotionConfig": {"min_moving_vr": null}})"),
                       "Expected number, found null");
}

TEST_F(ConfigLoaderTest, ThrowsOnNegativeThreshold)
{
    expect_load_throws(
        write_cfg(R"({"MotionConfig": {"min_moving_vr": -0.1}})"),
        "out of range parameter: MotionConfig.min_moving_vr=-0.1, must be in [0, inf]");
}

TEST_F(ConfigLoaderTest, AcceptsLargeThreshold)
{
    // min_moving_vr has no upper bound
    const auto cfg = rt::load_cfg(write_cfg(R"({"MotionConfig": {"min_moving_vr": 1e6}})"));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 1e6);
}
