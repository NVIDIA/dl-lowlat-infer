include(FetchContent)

# Downloaded only (a SOURCE_SUBDIR without a CMakeLists.txt keeps FetchContent_MakeAvailable from adding it), then added
# here EXCLUDE_FROM_ALL, so that only the targets the benchmarks link are built and nothing of it is installed.
FetchContent_Declare(
    googlebench
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.4
    SOURCE_SUBDIR no-cmake-build)
FetchContent_MakeAvailable(googlebench)
add_subdirectory(${googlebench_SOURCE_DIR} ${googlebench_BINARY_DIR} EXCLUDE_FROM_ALL)
