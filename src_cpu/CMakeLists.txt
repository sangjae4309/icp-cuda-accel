cmake_minimum_required(VERSION 3.18)
project(icp_cpu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen"
    "${CMAKE_CURRENT_BINARY_DIR}/eigen")
add_library(icp_core
    io.cpp
    kitti_parser.cpp
    pose.cpp
    icp_utils.cpp
    icp_step1_transform.cpp
    icp_step2_correspondence.cpp
    icp_step2_tiled.cpp
    icp_step2_voxel_grid.cpp
    ../src_gpu/icp_kdtree_build.cpp
    icp_step3_statistics.cpp
    icp_step4_solve.cpp
    icp_step5_update.cpp
    icp_log.cpp
    icp_run.cpp)
target_link_libraries(icp_core PRIVATE Eigen3::Eigen)
target_include_directories(icp_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(icp_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
# Keep the order of float distance operations consistent with CUDA.
# CPU pose and statistics use double precision.
target_compile_options(icp_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
set_source_files_properties(icp_step2_tiled.cpp PROPERTIES
    COMPILE_OPTIONS -fopenmp-simd)
add_executable(icp_run main.cpp)
target_link_libraries(icp_run PRIVATE icp_core)
