cmake_minimum_required(VERSION 3.18)
project(icp_cuda LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen"
    "${CMAKE_CURRENT_BINARY_DIR}/eigen")
add_library(icp_core
    io.cpp
    kitti_parser.cpp
    pose.cpp
    icp_step4_solve.cpp
    icp_step5_update.cpp
    icp_log.cpp
    icp_kdtree_build.cpp
    icp_run.cpp)
target_link_libraries(icp_core PRIVATE Eigen3::Eigen)
target_include_directories(icp_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(icp_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
# Preserve arithmetic order with contraction disabled. GPU pose, statistics
# and SVD use float under the user's explicit precision change; the independent
# CPU reference retains double pose/statistics. NN distances remain float.
target_compile_options(icp_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Pass -DCMAKE_CUDA_ARCHITECTURES=<actual GPU architecture>")
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
set_target_properties(icp_core PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
target_sources(icp_core PRIVATE
    icp_utils.cu
    icp_step1_transform.cu
    icp_step2_correspondence.cu
    icp_step2_kdtree.cu
    icp_step2_voxel_grid.cu
    icp_step3_statistics.cu)
target_compile_definitions(icp_core PUBLIC ICP_HAS_CUDA=1)
target_link_libraries(icp_core PUBLIC CUDA::cudart)
add_executable(icp_run main.cpp)
target_link_libraries(icp_run PRIVATE icp_core)
