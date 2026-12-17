include(FetchContent)

# Headers only (the tests use ${cutlass_SOURCE_DIR}/include): downloaded without adding CUTLASS's own CMake project (a
# SOURCE_SUBDIR without a CMakeLists.txt keeps FetchContent_MakeAvailable from adding it).
FetchContent_Declare(
    cutlass
    GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
    GIT_TAG v4.8.1
    SOURCE_SUBDIR no-cmake-build)
FetchContent_MakeAvailable(cutlass)
