cmake_minimum_required(VERSION 3.21)
project(radar_tracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# dependencies
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(Eigen3 REQUIRED NO_MODULE)

include(FetchContent)
FetchContent_Declare(HighFive
  GIT_REPOSITORY https://github.com/BlueBrain/HighFive.git
  GIT_TAG v2.10.1
  SOURCE_SUBDIR no-cmake
)
FetchContent_MakeAvailable(HighFive)

FetchContent_Declare(json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
)
FetchContent_MakeAvailable(json)

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

# library, future me add new .cpp files here as they are made
add_library(rt
  src/io/radarscenes_loader.cpp
  src/frame/frame_assembler.cpp
  src/geometry/geometry.cpp
  src/motion/motion_classification.cpp
  src/io/config_loader.cpp
  src/cluster/clustering.cpp
  src/track/kalman_filter.cpp
  src/track/association.cpp
  src/track/tracker.cpp
  src/pipeline.cpp
  src/io/track_writer.cpp
)

add_library(rt_eval
  src/eval/truth.cpp
  src/eval/metrics.cpp
)

target_include_directories(rt
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_include_directories(rt SYSTEM PRIVATE ${highfive_SOURCE_DIR}/include)
target_include_directories(rt_eval SYSTEM PRIVATE ${highfive_SOURCE_DIR}/include)

target_link_libraries(rt
  PUBLIC Eigen3::Eigen
  PRIVATE HDF5::HDF5 nlohmann_json::nlohmann_json
)

target_link_libraries(rt_eval
  PUBLIC rt
  PRIVATE HDF5::HDF5 nlohmann_json::nlohmann_json
)

target_compile_options(rt PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(rt_eval PRIVATE -Wall -Wextra -Wpedantic)

# executable
add_executable(run tools/run.cpp)
add_executable(rt_tests tests/loader_test.cpp tests/assembler_test.cpp tests/geometry_test.cpp tests/angles_test.cpp tests/motion_classification_test.cpp tests/config_loader_test.cpp tests/clustering_test.cpp tests/kalman_filter_test.cpp tests/association_test.cpp tests/tracker_test.cpp tests/truth_test.cpp tests/label_loader_test.cpp tests/metrics_test.cpp tests/metrics_summary_test.cpp tests/doppler_test.cpp tests/track_writer_test.cpp)
add_executable(eval tools/eval.cpp)

target_link_libraries(run PRIVATE rt)
target_link_libraries(eval PRIVATE rt_eval nlohmann_json::nlohmann_json)
target_compile_options(run PRIVATE -Wall -Wextra -Wpedantic)
target_compile_options(eval PRIVATE -Wall -Wextra -Wpedantic)

target_include_directories(rt_tests SYSTEM PRIVATE ${highfive_SOURCE_DIR}/include)
target_link_libraries(rt_tests PRIVATE rt rt_eval HDF5::HDF5 GTest::gtest_main)
target_compile_options(rt_tests PRIVATE -Wall -Wextra -Wpedantic)
# lets the tests load the real config/default.json
target_compile_definitions(rt_tests PRIVATE RT_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")

gtest_discover_tests(rt_tests)
