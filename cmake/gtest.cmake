include(FetchContent)

# Downloaded only (a SOURCE_SUBDIR without a CMakeLists.txt keeps FetchContent_MakeAvailable from adding it), then added
# here EXCLUDE_FROM_ALL, so that only the targets the tests link are built and nothing of it is installed.
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.17.0
    SOURCE_SUBDIR no-cmake-build)
FetchContent_MakeAvailable(googletest)
add_subdirectory(${googletest_SOURCE_DIR} ${googletest_BINARY_DIR} EXCLUDE_FROM_ALL)
