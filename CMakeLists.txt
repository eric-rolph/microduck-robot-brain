cmake_minimum_required(VERSION 3.20)
project(microduck_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization and warning flags
if(MSVC)
    add_compile_options(/O2 /W4 /permissive-)
else()
    add_compile_options(
        -O3
        -march=native
        -Wall
        -Wextra
        -Wpedantic
        -fno-omit-frame-pointer
    )
endif()

find_package(Threads REQUIRED)

# Link librt on Linux if present
if(UNIX AND NOT APPLE)
    find_library(LIBRT rt)
endif()

# Optional direct C++ ONNX Runtime discovery (set -DONNXRUNTIME_ROOT=/path/to/onnxruntime on CM4/Linux)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional root directory containing include/ and lib/ for ONNX Runtime C++")
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS
        "${ONNXRUNTIME_ROOT}/include"
        "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        /usr/local/include/onnxruntime
        /usr/include/onnxruntime
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS
        "${ONNXRUNTIME_ROOT}/lib"
        /usr/local/lib
        /usr/lib
)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ------------------------------------------------------------------------------
# 1. Real-Time Motor Daemon (robotd)
# ------------------------------------------------------------------------------
add_executable(robotd
    src/robotd_main.cpp
)

target_link_libraries(robotd PRIVATE
    Threads::Threads
    $<$<BOOL:${LIBRT}>:${LIBRT}>
)

if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    message(STATUS "Microduck robotd: ONNX Runtime C++ enabled (${ONNXRUNTIME_LIBRARY})")
    target_compile_definitions(robotd PRIVATE MICRODUCK_WITH_ONNXRUNTIME=1)
    target_include_directories(robotd PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(robotd PRIVATE "${ONNXRUNTIME_LIBRARY}")
else()
    message(STATUS "Microduck robotd: ONNX Runtime C++ not found; building with portable fallback (pass -DONNXRUNTIME_ROOT=... to enable)")
endif()

# ------------------------------------------------------------------------------
# 2. Behavior Tree IPC Bridge Node
# ------------------------------------------------------------------------------
add_executable(bt_bridge_node
    src/bt_bridge_node.cpp
)

target_link_libraries(bt_bridge_node PRIVATE
    Threads::Threads
    $<$<BOOL:${LIBRT}>:${LIBRT}>
)

# ------------------------------------------------------------------------------
# Install Rules
# ------------------------------------------------------------------------------
install(TARGETS robotd bt_bridge_node
    RUNTIME DESTINATION bin
)
