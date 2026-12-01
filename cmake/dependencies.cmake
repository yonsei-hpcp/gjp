# Third-party dependencies.
#
#   cuCollections  fetched at the commit used in the paper.
#   nlohmann/json  vendored in third_party/nlohmann
#   libcudf        installed by third_party/prepare_libcudf.sh

include(FetchContent)

find_package(CUDAToolkit REQUIRED)

FetchContent_Declare(
    cuco
    URL https://github.com/NVIDIA/cuCollections/archive/4454de4b878f31d41c5b7578fe6ca24bba5ea3f4.tar.gz
    SOURCE_SUBDIR headers-only
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(cuco)

add_library(cuco_headers INTERFACE)
target_include_directories(cuco_headers SYSTEM INTERFACE ${cuco_SOURCE_DIR}/include)

add_library(nlohmann_json_headers INTERFACE)
target_include_directories(nlohmann_json_headers SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

if(GJP_BUILD_CUDF)
    set(GJP_CUDF_PREFIX "${PROJECT_SOURCE_DIR}/third_party/libcudf" CACHE PATH
        "Prefix of the libcudf installation (third_party/prepare_libcudf.sh installs it here)")
    list(APPEND CMAKE_PREFIX_PATH "${GJP_CUDF_PREFIX}")
    find_package(cudf CONFIG REQUIRED)
endif()
