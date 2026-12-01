# Compared systems. Headers are included as <baselines/...> from the repository root.
add_library(gjp_baselines INTERFACE)
target_include_directories(gjp_baselines INTERFACE ${PROJECT_SOURCE_DIR})
target_link_libraries(gjp_baselines INTERFACE gjp CUDA::cusparse)

# PHJ-TR is the only baseline with a separately compiled source.
add_library(phj_tr STATIC phj_tr/phj_tr.cu)
target_link_libraries(phj_tr PUBLIC gjp_baselines)
