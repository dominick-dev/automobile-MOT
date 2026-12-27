#include "rt/configs.hpp"
#include "rt/io/config_loader.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fs = std::filesystem;

namespace
{

// Valid contents for each section. Tests swap out the one section they're testing so every
// other section stays valid, and a failure can only come from the thing under test.
constexpr std::string_view kValidMotion = R"({"min_moving_vr": 0.3})";
constexpr std::string_view kValidCluster = R"({"eps_m": 2.5, "min_pts": 2})";
constexpr std::string_view kValidTracker =
    R"({"sigma_accel": 2.5, "sigma_pos": 0.3, "sigma_vel_init": 10.0, "gate_threshold": 9.21, )"
    R"("sigma_doppler": 1.0, "doppler_gate": 9.0, )"
    R"("confirm_hits": 4, "confirm_window": 5, "misses_before_delete": 5})";

// Builds a full config file from one JSON value per section.
std::string make_cfg(std::string_view motion = kValidMotion,
                     std::string_view cluster = kValidCluster,
                     std::string_view tracker = kValidTracker)
{
    return std::format(R"({{"MotionConfig": {}, "ClusterConfig": {}, "TrackerConfig": {}}})",
                       motion, cluster, tracker);
}

// Builds a full config file whose TrackerConfig is `tracker`, every other section valid.
std::string make_tracker_cfg(std::string_view tracker)
{
    return make_cfg(kValidMotion, kValidCluster, tracker);
}

// Builds a full config file from the valid one with `from` swapped for `to`, so everything else in
// the file stays valid.
std::string make_cfg_replacing(std::string_view from, std::string_view to)
{
    std::string cfg = make_cfg();
    const auto pos = cfg.find(from);
    if (pos == std::string::npos)
    {
        throw std::logic_error(std::format("test bug: {} not in the valid config", from));
    }
    return cfg.replace(pos, from.size(), to);
}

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

// ---------------------------------------------------------------------------
// File and section structure
// ---------------------------------------------------------------------------

TEST_F(ConfigLoaderTest, LoadsValidConfig)
{
    const auto cfg = rt::load_cfg(write_cfg(make_cfg()));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 0.3);
    EXPECT_DOUBLE_EQ(cfg.cluster_cfg.eps_m, 2.5);
    EXPECT_EQ(cfg.cluster_cfg.min_pts, 2U);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.sigma_accel, 2.5);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.sigma_pos, 0.3);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.sigma_vel_init, 10.0);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.gate_threshold, 9.21);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.sigma_doppler, 1.0);
    EXPECT_DOUBLE_EQ(cfg.tracker_cfg.doppler_gate, 9.0);
    EXPECT_EQ(cfg.tracker_cfg.confirm_hits, 4U);
    EXPECT_EQ(cfg.tracker_cfg.confirm_window, 5U);
    EXPECT_EQ(cfg.tracker_cfg.misses_before_delete, 5U);
}

TEST_F(ConfigLoaderTest, LoadsDefaultConfigFile)
{
    // the real file, so a key renamed in the loader but not in default.json is caught. Doesn't
    // check the values, which are free to be tuned
    EXPECT_NO_THROW(static_cast<void>(rt::load_cfg(fs::path(RT_CONFIG_DIR) / "default.json")));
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
    expect_load_throws(write_cfg(std::format(R"({{"MotionConfig": {}}})", kValidMotion)),
                       "missing required section: ClusterConfig");
    expect_load_throws(write_cfg(std::format(R"({{"MotionConfig": {}, "ClusterConfig": {}}})",
                                             kValidMotion, kValidCluster)),
                       "missing required section: TrackerConfig");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownSection)
{
    expect_load_throws(write_cfg(std::format(R"({{"MotionConfig": {}, "ClusterConfig": {}, )"
                                             R"("TrackerConfig": {}, "MotoinConfig": {{}}}})",
                                             kValidMotion, kValidCluster, kValidTracker)),
                       "unknown key in config file: MotoinConfig");
}

TEST_F(ConfigLoaderTest, MisspelledSectionReportsTypoNotMissing)
{
    // the motion section is misspelled: the error should name the typo, not the missing section
    expect_load_throws(
        write_cfg(std::format(R"({{"MotoinConfig": {}, "ClusterConfig": {}, "TrackerConfig": {}}})",
                              kValidMotion, kValidCluster, kValidTracker)),
        "unknown key in config file: MotoinConfig");
}

TEST_F(ConfigLoaderTest, ThrowsOnNonObjectSection)
{
    expect_load_throws(write_cfg(make_cfg("5")), "expected MotionConfig to be an object");
    expect_load_throws(write_cfg(make_cfg("[1]")), "expected MotionConfig to be an object");
    expect_load_throws(write_cfg(make_cfg(kValidMotion, "5")),
                       "expected ClusterConfig to be an object");
    expect_load_throws(write_cfg(make_cfg(kValidMotion, "[1]")),
                       "expected ClusterConfig to be an object");
    expect_load_throws(write_cfg(make_tracker_cfg("5")), "expected TrackerConfig to be an object");
}

// ---------------------------------------------------------------------------
// MotionConfig
// ---------------------------------------------------------------------------

TEST_F(ConfigLoaderTest, AcceptsZeroThreshold)
{
    const auto cfg = rt::load_cfg(write_cfg(make_cfg(R"({"min_moving_vr": 0})")));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 0.0);
}

TEST_F(ConfigLoaderTest, AcceptsIntegerForDouble)
{
    // JSON stores 1 as an integer; it must still load into a double field
    const auto cfg = rt::load_cfg(write_cfg(make_cfg(R"({"min_moving_vr": 1})")));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 1.0);
}

TEST_F(ConfigLoaderTest, AcceptsLargeThreshold)
{
    // min_moving_vr has no upper bound
    const auto cfg = rt::load_cfg(write_cfg(make_cfg(R"({"min_moving_vr": 1e6})")));
    EXPECT_DOUBLE_EQ(cfg.motion_cfg.min_moving_vr, 1e6);
}

TEST_F(ConfigLoaderTest, ThrowsOnMissingKey)
{
    expect_load_throws(write_cfg(make_cfg("{}")),
                       "missing required config: MotionConfig.min_moving_vr");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownKey)
{
    expect_load_throws(write_cfg(make_cfg(R"({"min_moving_vr": 0.3, "min_movng_vr": 0.5})")),
                       "unknown key in MotionConfig: min_movng_vr");
}

TEST_F(ConfigLoaderTest, MisspelledKeyReportsTypoNotMissing)
{
    // the only key is misspelled: the error should name the typo
    expect_load_throws(write_cfg(make_cfg(R"({"min_movng_vr": 0.3})")),
                       "unknown key in MotionConfig: min_movng_vr");
}

TEST_F(ConfigLoaderTest, ThrowsOnWrongType)
{
    // checks the key and the type found, not the "Expected ..." wording
    const auto str = write_cfg(make_cfg(R"({"min_moving_vr": "0.3"})"));
    expect_load_throws(str, "wrong type for MotionConfig.min_moving_vr");
    expect_load_throws(str, "found string");
    expect_load_throws(write_cfg(make_cfg(R"({"min_moving_vr": true})")), "found boolean");
    expect_load_throws(write_cfg(make_cfg(R"({"min_moving_vr": null})")), "found null");
}

TEST_F(ConfigLoaderTest, ThrowsOnNegativeThreshold)
{
    expect_load_throws(
        write_cfg(make_cfg(R"({"min_moving_vr": -0.1})")),
        "out of range parameter: MotionConfig.min_moving_vr=-0.1, must be in [0, inf]");
}

// ---------------------------------------------------------------------------
// ClusterConfig
// ---------------------------------------------------------------------------

TEST_F(ConfigLoaderTest, ThrowsOnMissingClusterKeys)
{
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"min_pts": 2})")),
                       "missing required config: ClusterConfig.eps_m");
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5})")),
                       "missing required config: ClusterConfig.min_pts");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownClusterKey)
{
    expect_load_throws(
        write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 2, "minpts": 3})")),
        "unknown key in ClusterConfig: minpts");
}

TEST_F(ConfigLoaderTest, EpsMustBeAboveZero)
{
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 0, "min_pts": 2})")),
                       "out of range parameter: ClusterConfig.eps_m=0");
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": -1.5, "min_pts": 2})")),
                       "out of range parameter: ClusterConfig.eps_m=-1.5");
}

TEST_F(ConfigLoaderTest, AcceptsSmallAndIntegerEps)
{
    // any positive distance is valid, and a whole number loads into the double field
    auto cfg = rt::load_cfg(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 0.001, "min_pts": 2})")));
    EXPECT_DOUBLE_EQ(cfg.cluster_cfg.eps_m, 0.001);

    cfg = rt::load_cfg(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 3, "min_pts": 2})")));
    EXPECT_DOUBLE_EQ(cfg.cluster_cfg.eps_m, 3.0);
}

TEST_F(ConfigLoaderTest, ThrowsOnWrongTypeEps)
{
    const auto path = write_cfg(make_cfg(kValidMotion, R"({"eps_m": "2.5", "min_pts": 2})"));
    expect_load_throws(path, "wrong type for ClusterConfig.eps_m");
    expect_load_throws(path, "found string");
}

TEST_F(ConfigLoaderTest, MinPtsMustBeAtLeastOne)
{
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 0})")),
                       "out of range parameter: ClusterConfig.min_pts=0");

    const auto cfg =
        rt::load_cfg(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 1})")));
    EXPECT_EQ(cfg.cluster_cfg.min_pts, 1U);
}

TEST_F(ConfigLoaderTest, MinPtsRejectsNegative)
{
    // -1 is a JSON integer, but converting it to size_t would wrap to a huge count
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": -1})")),
                       "wrong type for ClusterConfig.min_pts");
}

TEST_F(ConfigLoaderTest, MinPtsRejectsDecimals)
{
    // 2.0 is rejected too: a count is written as a whole number
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 2.5})")),
                       "wrong type for ClusterConfig.min_pts");
    expect_load_throws(write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 2.0})")),
                       "wrong type for ClusterConfig.min_pts");
}

TEST_F(ConfigLoaderTest, MinPtsRejectsNonNumbers)
{
    const auto path = write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": "2"})"));
    expect_load_throws(path, "wrong type for ClusterConfig.min_pts");
    expect_load_throws(path, "found string");
}

TEST_F(ConfigLoaderTest, MinPtsKeepsLargeValuesExact)
{
    // too big for an int: must load exactly, not be truncated on the way into the struct
    const auto cfg = rt::load_cfg(
        write_cfg(make_cfg(kValidMotion, R"({"eps_m": 2.5, "min_pts": 99999999999})")));
    EXPECT_EQ(cfg.cluster_cfg.min_pts, 99999999999U);
}

// ---------------------------------------------------------------------------
// TrackerConfig
// ---------------------------------------------------------------------------

TEST_F(ConfigLoaderTest, ThrowsOnMissingTrackerKeys)
{
    expect_load_throws(write_cfg(make_tracker_cfg(R"({"sigma_pos": 0.3, "sigma_vel_init": 10})")),
                       "missing required config: TrackerConfig.sigma_accel");
    expect_load_throws(write_cfg(make_tracker_cfg(R"({"sigma_accel": 2.5, "sigma_vel_init": 10})")),
                       "missing required config: TrackerConfig.sigma_pos");
    expect_load_throws(write_cfg(make_tracker_cfg(R"({"sigma_accel": 2.5, "sigma_pos": 0.3})")),
                       "missing required config: TrackerConfig.sigma_vel_init");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("gate_threshold": 9.21, )", "")),
                       "missing required config: TrackerConfig.gate_threshold");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("sigma_doppler": 1.0, )", "")),
                       "missing required config: TrackerConfig.sigma_doppler");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("doppler_gate": 9.0, )", "")),
                       "missing required config: TrackerConfig.doppler_gate");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("confirm_hits": 4, )", "")),
                       "missing required config: TrackerConfig.confirm_hits");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("confirm_window": 5, )", "")),
                       "missing required config: TrackerConfig.confirm_window");
    expect_load_throws(write_cfg(make_cfg_replacing(R"(, "misses_before_delete": 5)", "")),
                       "missing required config: TrackerConfig.misses_before_delete");
}

TEST_F(ConfigLoaderTest, ThrowsOnUnknownTrackerKey)
{
    expect_load_throws(
        write_cfg(make_tracker_cfg(
            R"({"sigma_accel": 2.5, "sigma_pos": 0.3, "sigma_vel_init": 10, "sigma_vel": 5})")),
        "unknown key in TrackerConfig: sigma_vel");
}

TEST_F(ConfigLoaderTest, TrackerSigmasMustBeAboveZero)
{
    // a zero sigma makes a covariance singular, so every sigma must be strictly positive
    expect_load_throws(write_cfg(make_tracker_cfg(
                           R"({"sigma_accel": 0, "sigma_pos": 0.3, "sigma_vel_init": 10})")),
                       "out of range parameter: TrackerConfig.sigma_accel=0");
    expect_load_throws(write_cfg(make_tracker_cfg(
                           R"({"sigma_accel": 2.5, "sigma_pos": 0, "sigma_vel_init": 10})")),
                       "out of range parameter: TrackerConfig.sigma_pos=0");
    expect_load_throws(write_cfg(make_tracker_cfg(
                           R"({"sigma_accel": 2.5, "sigma_pos": 0.3, "sigma_vel_init": -1})")),
                       "out of range parameter: TrackerConfig.sigma_vel_init=-1");
}

TEST_F(ConfigLoaderTest, ThrowsOnWrongTypeTrackerSigma)
{
    const auto path = write_cfg(
        make_tracker_cfg(R"({"sigma_accel": "2.5", "sigma_pos": 0.3, "sigma_vel_init": 10})"));
    expect_load_throws(path, "wrong type for TrackerConfig.sigma_accel");
    expect_load_throws(path, "found string");
}

TEST_F(ConfigLoaderTest, GateThresholdMustBeAboveZero)
{
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("gate_threshold": 9.21)", R"("gate_threshold": 0)")),
        "out of range parameter: TrackerConfig.gate_threshold=0");
}

TEST_F(ConfigLoaderTest, DopplerSettingsMustBeAboveZero)
{
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("sigma_doppler": 1.0)", R"("sigma_doppler": 0)")),
        "out of range parameter: TrackerConfig.sigma_doppler=0");
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("doppler_gate": 9.0)", R"("doppler_gate": 0)")),
        "out of range parameter: TrackerConfig.doppler_gate=0");
}

TEST_F(ConfigLoaderTest, TrackCountsMustBeAtLeastOne)
{
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("confirm_hits": 4)", R"("confirm_hits": 0)")),
        "out of range parameter: TrackerConfig.confirm_hits=0");
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("confirm_window": 5)", R"("confirm_window": 0)")),
        "out of range parameter: TrackerConfig.confirm_window=0");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("misses_before_delete": 5)",
                                                    R"("misses_before_delete": 0)")),
                       "out of range parameter: TrackerConfig.misses_before_delete=0");
}

TEST_F(ConfigLoaderTest, ThrowsOnWrongTypeTrackCounts)
{
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("confirm_hits": 4)", R"("confirm_hits": 2.5)")),
        "wrong type for TrackerConfig.confirm_hits");
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("confirm_window": 5)", R"("confirm_window": "5")")),
        "wrong type for TrackerConfig.confirm_window");
    expect_load_throws(write_cfg(make_cfg_replacing(R"("misses_before_delete": 5)",
                                                    R"("misses_before_delete": -1)")),
                       "wrong type for TrackerConfig.misses_before_delete");
}

TEST_F(ConfigLoaderTest, TrackCountsKeepLargeValuesExact)
{
    // past 255, so storing them in a narrower type would silently wrap
    const auto cfg = rt::load_cfg(write_cfg(make_cfg_replacing(
        R"("confirm_hits": 4, "confirm_window": 5, "misses_before_delete": 5)",
        R"("confirm_hits": 260, "confirm_window": 300, "misses_before_delete": 256)")));
    EXPECT_EQ(cfg.tracker_cfg.confirm_hits, 260U);
    EXPECT_EQ(cfg.tracker_cfg.confirm_window, 300U);
    EXPECT_EQ(cfg.tracker_cfg.misses_before_delete, 256U);
}

TEST_F(ConfigLoaderTest, ConfirmHitsCantExceedWindow)
{
    // 6 hits in 5 frames is impossible, so no track would ever be confirmed
    expect_load_throws(
        write_cfg(make_cfg_replacing(R"("confirm_hits": 4)", R"("confirm_hits": 6)")),
        "confirm_hits (6) > confirm_window (5)");
}

TEST_F(ConfigLoaderTest, ConfirmHitsCanEqualWindow)
{
    const auto cfg =
        rt::load_cfg(write_cfg(make_cfg_replacing(R"("confirm_hits": 4)", R"("confirm_hits": 5)")));
    EXPECT_EQ(cfg.tracker_cfg.confirm_hits, 5U);
    EXPECT_EQ(cfg.tracker_cfg.confirm_window, 5U);
}
