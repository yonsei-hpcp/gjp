# Benchmark drivers. Headers are included as <bench/...> from the repository root; the dataset
# loaders read schema.json with nlohmann/json.
#
# One binary per experiment type; each run measures the method given by --method. Each binary is a
# single translation unit that includes the methods' headers.
add_library(gjp_bench INTERFACE)
target_link_libraries(gjp_bench INTERFACE gjp_baselines nlohmann_json_headers)

add_executable(gjp_join_project join_project/main.cu)       # Fig. 8, 9, 12
add_executable(gjp_multiway multiway/main.cu)               # Fig. 16
add_executable(gjp_join_aggregate join_aggregate/main.cu)   # Fig. 17
foreach(target gjp_join_project gjp_multiway gjp_join_aggregate)
    target_link_libraries(${target} PRIVATE gjp_bench phj_tr)
endforeach()

# cuDF baselines: libcudf needs C++20; they use only gjp/common and the driver headers.
if(GJP_BUILD_CUDF)
    add_library(gjp_cudf_bench INTERFACE)
    target_include_directories(gjp_cudf_bench INTERFACE
        ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR})
    target_compile_features(gjp_cudf_bench INTERFACE cxx_std_20 cuda_std_20)
    target_compile_options(gjp_cudf_bench INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>)
    target_link_libraries(gjp_cudf_bench INTERFACE cudf::cudf nlohmann_json_headers)
    # libcudf from conda-forge needs a newer C++ runtime than the system GCC's (e.g. GLIBCXX_3.4.31 on
    # Ubuntu 22.04 with GCC 11). The prefix ships that runtime, so link libstdc++/libgcc_s from the
    # prefix and give the binaries an rpath to it; no environment activation is needed to run them.
    # The rpath is set explicitly because CMake adds none when nvcc links the executable.
    target_link_directories(gjp_cudf_bench INTERFACE "${GJP_CUDF_PREFIX}/lib")
    target_link_options(gjp_cudf_bench INTERFACE "LINKER:-rpath,${GJP_CUDF_PREFIX}/lib")

    add_executable(cudf_join_project join_project/cudf.cu)
    add_executable(cudf_multiway multiway/cudf.cu)
    add_executable(cudf_join_aggregate join_aggregate/cudf.cu)
    foreach(target cudf_join_project cudf_multiway cudf_join_aggregate)
        target_link_libraries(${target} PRIVATE gjp_cudf_bench)
    endforeach()
endif()
